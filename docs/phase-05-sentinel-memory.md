# Phase 5 — SENTINEL + MEMORY (in progress)

## First increment: local event timeline

The dashboard has an opt-in **SENTINEL · Event timeline** switch. Start the camera, enable **Record events locally**, and apply changes. The switch resets to off on every pipeline start. With it enabled, the timeline currently records successful manual/AIR ROI selections and OMNI object selection actions as **observed actions**, plus smoking flag transitions as **inferred model output**. A smoking flag is not proof of smoking. No events are emitted for object disappearance, and an object track ID is not a durable identity.

Records include UTC time when the event is processed, source, event kind, evidence classification, session-local subject ID and frame ID. The display shows the newest 20 under **SENTINEL timeline**. No image, video, embeddings, labels or snapshots are saved by the new timeline. A dedicated bounded worker writes to SQLite, with a 128-event queue; queue drops and write errors are exposed on the dashboard while frames are flowing. After disabling the switch, already-queued events may finish writing, but no new ones are accepted. A clean shutdown allows the queue to drain. If the process is forcibly killed, queued events may be lost. A failed writer is not automatically restarted; restart the pipeline after addressing the reported error.

The database is `sentinel-events.sqlite3` inside the configured snapshot directory, created only when an enabled event is first queued. New databases are created with owner-only permissions; existing files retain their permissions. The filename is Git-ignored. Recording defaults to off, but the dashboard can still display events from earlier opt-in sessions. To erase the new history for now, stop the camera and delete that database and any SQLite journal files; a deletion interface and retention policy are not implemented yet. Do not delete it while the pipeline is active.

**Privacy distinction:** this switch controls only the new SENTINEL timeline. The pre-existing smoking event history and any manually requested or smoking-triggered snapshots retain their existing behavior and configuration. Their data is separate.

## Verification

- Unit tests cover default-off behavior, no database creation on read or disabled recording, validation of the opt-in control and evidence classes, SQLite persistence, restricted file permissions, and ordering.
- A synthetic-frame pipeline test selects ROIs before, during and after recording; only the enabled selection is stored. No live webcam or personal imagery was used.
- A browser session used a temporary snapshot directory and synthetic frames. A selection while off produced no entry; enabling produced one observed ROI event in the dashboard; disabling and selecting again left the count unchanged. The dashboard and pipeline stopped normally.
- The existing test suite, linter and JavaScript syntax check are run as part of this increment. See the session report for exact results.

## Remaining Phase 5 work

- Add and validate polygon zones, dwell/cooldown rules, dry-run visualization and local notifications.
- Implement opt-in last-seen recall, retention limits, storage meter and deletion of linked data; decide whether to add optional thumbnails only after the privacy controls exist.
- Compare label-based search with a small visual embedding index on a representative dataset before considering a vector database.
- Extend the shared timeline to more event types with clear evidence semantics, retention and explicit deletion. Do not claim that a tracking gap proves removal.
- Test fault handling on a full filesystem, sustained write pressure, user-driven stop/restart, camera interruption and real use; those have not been validated in this increment.
