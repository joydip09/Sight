"""Opt-in bounded local event timeline. No image data or inferred removals."""
from datetime import datetime, timezone
import os
from pathlib import Path
from queue import Empty, Full, Queue
import sqlite3
import threading


class Timeline:
    def __init__(self, path, capacity=128):
        self.path = Path(path)
        self.queue = Queue(maxsize=capacity)
        self.thread = None
        self.dropped = 0
        self.error = ''
        self.stopping = threading.Event()

    def record(self, enabled, source, kind, evidence, subject, *, frame_id):
        if not enabled:
            return False
        if evidence not in ('observed', 'inferred'):
            raise ValueError('Evidence must be observed or inferred')
        for name, value in [('source', source), ('kind', kind), ('subject', subject)]:
            if not isinstance(value, str) or not value or len(value) > 120 or not value.isprintable():
                raise ValueError(f'Invalid {name}')
        if type(frame_id) is not int or frame_id < 0:
            raise ValueError('Invalid frame ID')
        if self.stopping.is_set() or self.error:
            self.dropped += 1
            return False
        event = (datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
                 source, kind, evidence, subject, frame_id)
        try:
            self.queue.put_nowait(event)
        except Full:
            self.dropped += 1
            return False
        if self.thread is None:
            self.thread = threading.Thread(target=self._write, name='sight-timeline', daemon=True)
            self.thread.start()
        return True

    def _write(self):
        connection = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(fd)
            connection = sqlite3.connect(self.path, timeout=.2)
            connection.execute('CREATE TABLE IF NOT EXISTS events ('
                               'id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, source TEXT NOT NULL, '
                               'kind TEXT NOT NULL, evidence TEXT NOT NULL, subject TEXT NOT NULL, '
                               'frame_id INTEGER NOT NULL)')
            connection.commit()
            while not self.stopping.is_set() or not self.queue.empty():
                try:
                    event = self.queue.get(timeout=.1)
                except Empty:
                    continue
                try:
                    connection.execute('INSERT INTO events(timestamp, source, kind, evidence, subject, frame_id) '
                                       'VALUES (?, ?, ?, ?, ?, ?)', event)
                    connection.commit()
                finally:
                    self.queue.task_done()
        except (OSError, sqlite3.Error) as exc:
            self.error = str(exc)[:160]
        finally:
            if connection is not None:
                connection.close()

    def close(self):
        self.stopping.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                self.error = 'Timeline writer did not stop within 3 seconds'


def read_events(path, limit=20):
    path = Path(path)
    if not path.is_file():
        return []
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=.2) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(
            'SELECT id, timestamp, source, kind, evidence, subject, frame_id FROM events '
            'ORDER BY id DESC LIMIT ?', (max(1, min(int(limit), 100)),))]
