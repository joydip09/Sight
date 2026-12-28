"""Sight: local webcam detection, tracking and preview."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from queue import Empty, Queue
import time
import threading
import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import sys
from typing import Callable

import cv2
import numpy as np

try:
    from .detection_types import Detection, TrackingStatus as TrackingStatus
    from .detectors import FaceDetector
    from .camera import CameraStream
    from .foundation import Module, Resources, Scene
    from .air import Hands, MODES as AIR_MODES
    from .air_runtime import Air
    from .omni import Omni
    from .spectre import Effects
    from .spatial import Spatial
    from .sentinel import Timeline
    from . import omni_controls
    from .config import load_config
    from .event_history import SmokingEventHistory
    from .rendering import (
        draw_detections,
        draw_quit_smoking_overlay,
        draw_roi,
        draw_status_panel,
    )
    from .tracking import FaceTrackManager, RoiTracker
    from .web_preview import WebPreview
except ImportError:  # Allow: python python/detection_pipeline.py
    from detection_types import Detection, TrackingStatus as TrackingStatus
    from detectors import FaceDetector
    from camera import CameraStream
    from foundation import Module, Resources, Scene
    from air import Hands, MODES as AIR_MODES
    from air_runtime import Air
    from omni import Omni
    from spectre import Effects
    from spatial import Spatial
    from sentinel import Timeline
    import omni_controls
    from config import load_config
    from event_history import SmokingEventHistory
    from rendering import (
        draw_detections,
        draw_quit_smoking_overlay,
        draw_roi,
        draw_status_panel,
    )
    from tracking import FaceTrackManager, RoiTracker
    from web_preview import WebPreview


class Mode(str, Enum):
    FACE = "face"
    SMOKING = "smoking"
    MONITOR = 'monitor'


@dataclass
class ControlState:
    mode: Mode = Mode.MONITOR
    smoking_confidence: float = 0.55
    overlays: bool = True
    save_snapshot: bool = False
    smoking_enabled: bool = True
    smoking_paused: bool = False
    smoking_min_hits: int = 5
    smoking_clear_frames: int = 20
    smoking_reset: bool = False
    snapshot_on_quit_smoking: bool = True
    roi_selection: tuple[float, float, float, float] | None = None
    roi_clear: bool = False
    target_cycle: bool = False
    air_mode: str = 'off'
    air_clear: bool = False
    omni_mode: str = 'off'
    omni_query: str = omni_controls.DEFAULTS['omni_query']
    spectre: str = 'normal'
    split: int = 100
    object_id: str | None = None
    object_label: str | None = None
    new_example: bool = False
    depth_view: str = 'off'
    pose_enabled: bool = False
    mesh_enabled: bool = False
    anchor_text: str | None = None
    timeline_enabled: bool = False


TARGET_OFFSET_CALLBACK_ENABLED = False
TARGET_OFFSET_CALLBACK: Callable[[int, int], None] | None = None


def send_target_offset(dx: int, dy: int) -> None:
    """Optional external-controller hook; disabled until explicitly enabled."""

    if TARGET_OFFSET_CALLBACK_ENABLED and TARGET_OFFSET_CALLBACK is not None:
        TARGET_OFFSET_CALLBACK(int(dx), int(dy))


def configure_target_offset_callback(
    callback: Callable[[int, int], None] | None, enabled: bool = True
) -> None:
    """Install a future HTTP/WebSocket sender without changing the vision loop."""

    global TARGET_OFFSET_CALLBACK, TARGET_OFFSET_CALLBACK_ENABLED
    TARGET_OFFSET_CALLBACK = callback
    TARGET_OFFSET_CALLBACK_ENABLED = enabled and callback is not None


def relative_offset(
    frame_size: tuple[int, int], center: tuple[int, int]
) -> tuple[int, int]:
    """Return target center offset (dx, dy) from the frame center."""

    width, height = frame_size
    return center[0] - width // 2, center[1] - height // 2


def _apply_roi_selection(
    state: ControlState, roi: RoiTracker, frame: np.ndarray
) -> None:
    selection = state.roi_selection
    state.roi_selection = None
    if selection is None:
        return
    x, y, width, height = selection
    frame_height, frame_width = frame.shape[:2]
    left = min(frame_width - 1, math.floor(x * frame_width))
    top = min(frame_height - 1, math.floor(y * frame_height))
    right = min(frame_width, math.ceil((x + width) * frame_width))
    bottom = min(frame_height, math.ceil((y + height) * frame_height))
    try:
        selected = roi.select_bbox(
            frame, (left, top, max(1, right - left), max(1, bottom - top))
        )
    except (RuntimeError, cv2.error) as error:
        print(f"roi_error={error}", flush=True)
        return
    if not selected:
        print("roi_error=selected ROI is empty", flush=True)


class DetectionPipeline:
    """Run face tracking and face-context smoking detection."""

    def __init__(
        self,
        *,
        face_detector: FaceDetector | None = None,
        smoking_model: str | None = None,
        smoking_confidence: float = 0.55,
        face_backend: str = "haar",
        yunet_model: str | Path | None = None,
        face_detection_interval: int = 1,
        smoking_detection_interval: int = 1,
    ) -> None:
        self.face_lane = Module('face', lambda: face_detector or FaceDetector(
            backend=face_backend, yunet_model=yunet_model), lambda obj, image: obj.detect(image),
            interval=max(1, int(face_detection_interval)))
        self.smoke_lane = Module('smoking', self._new_smoking_detector,
                                 lambda obj, *args, **kw: obj.update(*args, **kw),
                                 interval=max(1, int(smoking_detection_interval)))
        self.live = False
        self.face_tracker = FaceTrackManager()
        self.smoking_model = smoking_model
        self.smoking_confidence = smoking_confidence
        self.last_smoking_result = None
        self.smoking_enabled = True
        self.smoking_paused = False
        self.smoking_min_hits = 5
        self.smoking_clear_frames = 20
        self.face_detection_interval = max(1, int(face_detection_interval))
        self.smoking_detection_interval = max(1, int(smoking_detection_interval))
        self._frame_index = 0
        self._last_faces: list[Detection] | None = None
        self._face_failure_reported = False
        self._smoking_failure_reported = False

    def set_smoking_confidence(self, confidence: float) -> None:
        self.smoking_confidence = float(np.clip(confidence, 0.01, 0.99))
        if self.smoking_detector is not None:
            self.smoking_detector.confidence = self.smoking_confidence

    def configure_smoking(
        self, *, enabled: bool, paused: bool, min_hits: int, clear_after_frames: int
    ) -> None:
        self.smoking_enabled = bool(enabled)
        self.smoking_paused = bool(paused)
        self.smoking_min_hits = max(1, int(min_hits))
        self.smoking_clear_frames = max(1, int(clear_after_frames))
        if self.smoking_detector is not None:
            self.smoking_detector.configure_debounce(
                min_hits=min_hits, clear_after_frames=clear_after_frames
            )

    def reset_smoking_flag(self) -> None:
        if self.smoking_detector is not None:
            self.smoking_detector.reset_smoking_flag()
        self.last_smoking_result = None

    @property
    def face_detector(self):
        return self.face_lane.instance

    @property
    def smoking_detector(self):
        return self.smoke_lane.instance

    def _new_smoking_detector(self):
        try:
            from .smoking_detector import SmokingDetector
        except ImportError:
            from smoking_detector import SmokingDetector
        return SmokingDetector(self.smoking_model, confidence=self.smoking_confidence)

    def _get_smoking_detector(self):
        self.smoke_lane.load(block=not self.live)
        return self.smoking_detector

    def health(self):
        return {lane.name: lane.health() for lane in (self.face_lane, self.smoke_lane)}

    def reset_scene(self):
        self.face_tracker = FaceTrackManager()
        self._last_faces = self.last_smoking_result = None
        self.smoke_lane.release()
        self.face_lane.release()

    def close(self):
        self.face_lane.close()
        self.smoke_lane.close()

    def _tracked_faces(self, frame: np.ndarray) -> list[Detection]:
        if self._last_faces is None or self.face_lane.due(self._frame_index):
            try:
                raw_faces = self.face_lane.process(frame) or []
            except Exception as error:
                if not self._face_failure_reported:
                    warnings.warn(f"Face detector failed; tracking will continue: {error}", RuntimeWarning)
                    self._face_failure_reported = True
                raw_faces = []
            self._last_faces = self.face_tracker.update(raw_faces)
        else:
            self._last_faces = self.face_tracker.update([])
        return list(self._last_faces)

    def detect(self, frame: np.ndarray, mode: Mode) -> list[Detection]:
        return self.track(frame, mode)

    def track(self, frame: np.ndarray, mode: Mode) -> list[Detection]:
        """Run face tracking and optional face-context smoking inference."""
        self._frame_index += 1
        detections: list[Detection] = []
        if mode != Mode.SMOKING or not self.smoking_enabled:
            self.smoke_lane.release()
            self.last_smoking_result = None
            if mode == Mode.MONITOR:
                self.face_lane.release()
                if self._last_faces is not None:
                    self.face_tracker = FaceTrackManager()
                    self._last_faces = None
                return []
            return self._tracked_faces(frame)
        if self.smoking_paused:
            self.last_smoking_result = None
            return self._tracked_faces(frame)
        if mode == Mode.SMOKING:
            faces = self._tracked_faces(frame)
            try:
                smoking = self._get_smoking_detector()
            except Exception as error:
                self.smoke_lane.error = str(error)[:160]
                self.last_smoking_result = None
                return faces
            if smoking is None:
                self.last_smoking_result = None
                return faces
            smoking.confidence = self.smoking_confidence
            smoking.configure_debounce(
                min_hits=self.smoking_min_hits,
                clear_after_frames=self.smoking_clear_frames,
            )
            run_smoking_inference = (
                not smoking.using_custom_model
                or self.smoke_lane.due(self._frame_index)
                or smoking.last_detections is None
            )
            try:
                result = self.smoke_lane.process(frame, faces, run_inference=run_smoking_inference)
                if result is None:
                    self.last_smoking_result = None
                    return faces
            except Exception as error:
                if not self._smoking_failure_reported:
                    warnings.warn(f"Smoking detector failed; smoking cues disabled: {error}", RuntimeWarning)
                    self._smoking_failure_reported = True
                self.last_smoking_result = None
                return faces
            self.last_smoking_result = result
            detections.extend(
                Detection("face", face.confidence, face.bbox, track_id=face.track_id)
                for face in result.face_tracks
            )
            detections.extend(
                Detection(item.label, item.confidence, item.bbox, track_id=item.face_id)
                for item in result.detections
            )
        return detections


class ControlPanel:
    """OpenCV trackbar panel for runtime vision and camera controls."""

    WINDOW = "Detection controls"

    def __init__(self, state: ControlState, *, show_window: bool = True) -> None:
        self.state = state
        self.show_window = show_window
        if not self.show_window:
            return
        cv2.namedWindow(self.WINDOW, cv2.WINDOW_NORMAL)
        cv2.createTrackbar("Mode 0=face 1=smoking 2=monitor", self.WINDOW, list(Mode).index(state.mode), len(Mode) - 1, lambda _: None)
        cv2.createTrackbar("Smoking confidence %", self.WINDOW, int(state.smoking_confidence * 100), 99, lambda _: None)
        cv2.createTrackbar("Overlays 0/1", self.WINDOW, int(state.overlays), 1, lambda _: None)
        cv2.createTrackbar("Save snapshot", self.WINDOW, 0, 1, lambda _: None)
        cv2.createTrackbar("Smoking enabled 0/1", self.WINDOW, int(state.smoking_enabled), 1, lambda _: None)
        cv2.createTrackbar("Pause smoking 0/1", self.WINDOW, int(state.smoking_paused), 1, lambda _: None)
        cv2.createTrackbar("Smoking hits", self.WINDOW, state.smoking_min_hits, 10, lambda _: None)
        cv2.createTrackbar("Smoking cooldown", self.WINDOW, state.smoking_clear_frames, 60, lambda _: None)
        cv2.createTrackbar("Reset smoking flag", self.WINDOW, 0, 1, lambda _: None)
        cv2.createTrackbar("Snapshot on Quit 0/1", self.WINDOW, int(state.snapshot_on_quit_smoking), 1, lambda _: None)

    def apply_remote_command(self, command: dict[str, object]) -> None:
        trackbars = {
            "mode": ("Mode 0=face 1=smoking 2=monitor", self.WINDOW),
            "smoking_confidence": ("Smoking confidence %", self.WINDOW),
            "overlays": ("Overlays 0/1", self.WINDOW),
            "save_snapshot": ("Save snapshot", self.WINDOW),
            "smoking_enabled": ("Smoking enabled 0/1", self.WINDOW),
            "smoking_paused": ("Pause smoking 0/1", self.WINDOW),
            "smoking_min_hits": ("Smoking hits", self.WINDOW),
            "smoking_clear_frames": ("Smoking cooldown", self.WINDOW),
            "smoking_reset": ("Reset smoking flag", self.WINDOW),
            "snapshot_on_quit_smoking": ("Snapshot on Quit 0/1", self.WINDOW),
        }
        special_controls = {"roi_selection", "roi_clear", "target_cycle", 'air_mode', 'air_clear'}
        unknown = set(command) - set(trackbars) - special_controls - omni_controls.FIELDS
        if unknown:
            raise ValueError(f"Unknown live control(s): {', '.join(sorted(unknown))}")
        for name, value in omni_controls.validate(command).items():
            setattr(self.state, name, value)
        for name, value in command.items():
            if name in omni_controls.FIELDS:
                continue
            if name == 'air_mode':
                if value not in AIR_MODES:
                    raise ValueError('Unknown AIR tool')
                self.state.air_mode = value
                continue
            if name == "roi_selection":
                if not isinstance(value, (list, tuple)) or len(value) != 4:
                    raise ValueError("roi_selection must contain four normalized numbers")
                if any(
                    isinstance(item, bool)
                    or not isinstance(item, (int, float))
                    or not math.isfinite(float(item))
                    for item in value
                ):
                    raise ValueError("roi_selection values must be finite numbers")
                x, y, width, height = (float(item) for item in value)
                if (
                    not 0 <= x < 1
                    or not 0 <= y < 1
                    or width <= 0
                    or height <= 0
                    or x + width > 1
                    or y + height > 1
                ):
                    raise ValueError("roi_selection must fit inside the preview")
                self.state.roi_selection = (x, y, width, height)
                continue
            if name in {"roi_clear", "target_cycle", 'air_clear'}:
                if type(value) is not bool:
                    raise ValueError(f"{name} must be a boolean")
                setattr(self.state, name, value)
                continue
            if name == "mode":
                if not isinstance(value, str):
                    raise ValueError("mode must be a string")
                try:
                    position = list(Mode).index(Mode(value))
                except ValueError as error:
                    raise ValueError(f"Unsupported mode: {value}") from error
                self.state.mode = Mode(value)
            elif name == "smoking_confidence":
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("smoking_confidence must be numeric")
                confidence = float(value)
                if not math.isfinite(confidence) or not 0.01 <= confidence <= 0.99:
                    raise ValueError("smoking_confidence must be between 0.01 and 0.99")
                self.state.smoking_confidence = confidence
                position = round(confidence * 100)
            elif name in {"overlays", "save_snapshot", "smoking_enabled", "smoking_paused",
                          "smoking_reset", "snapshot_on_quit_smoking"}:
                if type(value) is not bool:
                    raise ValueError(f"{name} must be a boolean")
                setattr(self.state, name, value)
                position = int(value)
            elif name in {"smoking_min_hits", "smoking_clear_frames"}:
                if type(value) is not int:
                    raise ValueError(f"{name} must be an integer")
                maximum = 60 if name == "smoking_clear_frames" else 10
                minimum = 1
                if not minimum <= value <= maximum:
                    raise ValueError(f"{name} must be between {minimum} and {maximum}")
                setattr(self.state, name, value)
                position = value
            else:
                raise ValueError(f"Unsupported live control: {name}")
            if self.show_window:
                trackbar, window = trackbars[name]
                cv2.setTrackbarPos(trackbar, window, position)

    def read(self) -> ControlState:
        if not self.show_window:
            return self.state
        mode_index = cv2.getTrackbarPos("Mode 0=face 1=smoking 2=monitor", self.WINDOW)
        smoking_confidence = max(
            0.01, cv2.getTrackbarPos("Smoking confidence %", self.WINDOW) / 100.0
        )
        self.state.mode = list(Mode)[min(mode_index, len(Mode) - 1)]
        self.state.smoking_confidence = smoking_confidence
        self.state.overlays = bool(cv2.getTrackbarPos("Overlays 0/1", self.WINDOW))
        self.state.save_snapshot = bool(cv2.getTrackbarPos("Save snapshot", self.WINDOW))
        self.state.smoking_enabled = bool(cv2.getTrackbarPos("Smoking enabled 0/1", self.WINDOW))
        self.state.smoking_paused = bool(cv2.getTrackbarPos("Pause smoking 0/1", self.WINDOW))
        self.state.smoking_min_hits = max(1, cv2.getTrackbarPos("Smoking hits", self.WINDOW))
        self.state.smoking_clear_frames = max(1, cv2.getTrackbarPos("Smoking cooldown", self.WINDOW))
        self.state.smoking_reset = bool(cv2.getTrackbarPos("Reset smoking flag", self.WINDOW))
        self.state.snapshot_on_quit_smoking = bool(cv2.getTrackbarPos("Snapshot on Quit 0/1", self.WINDOW))
        return self.state

    def reset_snapshot_button(self) -> None:
        if self.show_window:
            cv2.setTrackbarPos("Save snapshot", self.WINDOW, 0)
        self.state.save_snapshot = False

    def reset_smoking_button(self) -> None:
        if self.show_window:
            cv2.setTrackbarPos("Reset smoking flag", self.WINDOW, 0)
        self.state.smoking_reset = False

    def close(self) -> None:
        if self.show_window:
            cv2.destroyWindow(self.WINDOW)



def run_preview(
    stream: CameraStream,
    pipeline: DetectionPipeline,
    mode: Mode = Mode.MONITOR,
    snapshot_dir: Path = Path("snapshots"),
    remote_commands: Queue[dict[str, object]] | None = None,
    web_preview: bool = False,
) -> None:
    """Run the pipeline with native controls or a browser-hosted preview."""

    window = "Sight | t:target h:history r:select ROI x:clear q/ESC:quit"
    state = ControlState(mode=mode, smoking_confidence=pipeline.smoking_confidence)
    controls = ControlPanel(state, show_window=not web_preview)
    roi_lane = Module('roi', RoiTracker, lambda obj, image: obj.update(image),
                      budget=.15, preserve_state=True)
    roi_lane.load()
    roi = roi_lane.instance

    def clear_roi():
        nonlocal roi
        # A native call can still be draining. Never mutate its tracker concurrently.
        roi_lane.release()
        roi = RoiTracker()
        roi_lane.instance = roi

    resources = Resources()
    air = Air(Hands)
    omni = Omni()
    effects = Effects()
    spatial = Spatial()
    timeline = Timeline(snapshot_dir / 'sentinel-events.sqlite3')
    timeline_selected = None
    pipeline.live = True
    lost = False
    preview_server: WebPreview | None = None
    history = SmokingEventHistory(snapshot_dir / "smoking_events.jsonl")
    history_visible = False
    last_report = 0.0
    frame_count = 0
    fps_started = time.monotonic()
    fps = 0.0
    capture_fps = 0.0
    last_stats_time = fps_started
    last_decoded_frames = 0
    last_sequence = -1
    last_received = 0.0
    last_frame_shape = (480, 640)
    last_processing_ms = 0.0
    previous_quit_flag = False
    smoking_flags: dict[int, bool] = {}
    selected_target: tuple[str, int | str | None] | None = None
    existing_snapshots = sorted(snapshot_dir.glob("snapshot_*.jpg"))
    snapshot_count = len(existing_snapshots)
    last_snapshot = (
        str(existing_snapshots[-1].resolve()) if existing_snapshots else None
    )

    try:
        if web_preview:
            preview_server = WebPreview()
            print(f"preview_url={preview_server.url}", flush=True)
        stream.start()
        while True:
            packet = stream.read_latest(after_sequence=last_sequence, timeout=0.1)
            if packet is None:
                _apply_remote_commands(controls, remote_commands)
                state = controls.read()
                if last_sequence >= 0 and not lost and time.monotonic() - last_received >= .65:
                    lost = True
                    air.disable()
                    omni.reset()
                    effects = Effects()
                    clear_roi()
                    if hasattr(pipeline, 'reset_scene'):
                        pipeline.reset_scene()
                    smoking_flags.clear()
                    previous_quit_flag = False
                    selected_target = None
                if state.roi_clear:
                    clear_roi()
                    state.roi_clear = False
                if preview_server is not None:
                    # A single missed read at 10 FPS is not a camera disconnect.
                    if last_sequence < 0 or time.monotonic() - last_received >= 0.65:
                        preview_server.publish(np.zeros((*last_frame_shape, 3), dtype=np.uint8),
                                               {'waiting': True, 'boxes': []})
                    continue
                stats = stream.stats
                waiting = np.zeros((*last_frame_shape, 3), dtype=np.uint8)
                draw_status_panel(
                    waiting,
                    [
                        f"CAMERA WAITING | {stats.reconnects} reconnects",
                        f"Invalid frames: {stats.invalid_frames} | dropped: {stats.dropped_frames}",
                        f"Mode: {state.mode.value} | waiting for webcam",
                    ],
                    accent=(0, 165, 255),
                    history_lines=_event_history_lines(history) if history_visible else (),
                )
                cv2.imshow(window, waiting)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("h"):
                    history_visible = not history_visible
                continue
            last_sequence = packet.sequence
            lost = False
            last_received = time.monotonic()
            last_frame_shape = packet.image.shape[:2]
            processing_start = time.monotonic()
            _apply_remote_commands(controls, remote_commands)
            state = controls.read()
            interaction = air.step(packet, state)
            roi_selection_requested = state.roi_selection is not None
            if state.roi_clear:
                clear_roi()
                state.roi_clear = False
            if state.roi_selection is not None:
                if roi_lane.future is not None:
                    clear_roi()
                _apply_roi_selection(state, roi, packet.image)
                if interaction and 'selection' in interaction:
                    selected_target = ('roi', roi.tracker_id)
            pipeline.set_smoking_confidence(state.smoking_confidence)
            pipeline.configure_smoking(
                enabled=state.smoking_enabled,
                paused=state.smoking_paused,
                min_hits=state.smoking_min_hits,
                clear_after_frames=state.smoking_clear_frames,
            )
            if state.smoking_reset:
                pipeline.reset_smoking_flag()
                controls.reset_smoking_button()
            detections = pipeline.track(packet.image, state.mode)
            smoking_result = pipeline.last_smoking_result if state.mode == Mode.SMOKING else None
            smoking_flag = bool(smoking_result and smoking_result.smoking_flag)
            state_changes = []
            if smoking_result is not None:
                for smoking_state in smoking_result.states:
                    was_smoking = smoking_flags.get(smoking_state.face_id, False)
                    if was_smoking != smoking_state.smoking_flag:
                        state_changes.append((smoking_state, was_smoking))
                    smoking_flags[smoking_state.face_id] = smoking_state.smoking_flag
                active_face_ids = {item.face_id for item in smoking_result.states}
                smoking_flags = {
                    face_id: value
                    for face_id, value in smoking_flags.items()
                    if face_id in active_face_ids
                }
            if state.mode != Mode.SMOKING or not state.smoking_enabled:
                previous_quit_flag = False
                smoking_flags.clear()
            roi_bbox, roi_status = None, TrackingStatus.LOST
            if roi.active:
                try:
                    result = roi_lane.process(packet.image)
                    if result is not None:
                        roi_bbox, roi_status = result
                except (RuntimeError, cv2.error) as error:
                    print(f'roi_error={error}', flush=True)
                    clear_roi()
                    roi_lane.error = str(error)[:160]

            objects = omni.step(packet, state, roi_bbox if roi_status != TrackingStatus.LOST else None, interaction)
            height, width = packet.image.shape[:2]
            target_points: dict[
                tuple[str, int | str | None],
                tuple[str, tuple[int, int], tuple[int, int]],
            ] = {}
            for detection in detections:
                center = detection.center
                key = (detection.label, detection.track_id)
                target_points[key] = (
                    detection.label,
                    center,
                    relative_offset((width, height), center),
                )
            roi_key = ("roi", roi.tracker_id)
            if roi_bbox is not None:
                x, y, box_width, box_height = roi_bbox
                center = (x + box_width // 2, y + box_height // 2)
                target_points[roi_key] = (
                    roi.tracker_id,
                    center,
                    relative_offset((width, height), center),
                )
            target_keys = list(target_points)
            if selected_target not in target_points:
                selected_target = target_keys[0] if target_keys else None
            if state.target_cycle and target_keys:
                current = target_keys.index(selected_target) if selected_target in target_keys else -1
                selected_target = target_keys[(current + 1) % len(target_keys)]
                state.target_cycle = False

            quit_triggered = smoking_flag and not previous_quit_flag
            save_frame = state.save_snapshot or (quit_triggered and state.snapshot_on_quit_smoking)
            raster = preview_server is None or save_frame
            if raster:
                frame = packet.image.copy()
            if raster and state.overlays:
                draw_detections(frame, detections, selected_target)
                draw_roi(
                    frame,
                    roi_bbox,
                    roi_status,
                    roi.tracker_id,
                    selected=selected_target == roi_key,
                )

            now = time.monotonic()
            frame_count += 1
            elapsed = now - fps_started
            last_processing_ms = (now - processing_start) * 1000.0
            if elapsed >= 1.0:
                fps = frame_count / max(0.001, elapsed)
                frame_count = 0
                fps_started = now
            stats = stream.stats
            stats_elapsed = now - last_stats_time
            if stats_elapsed >= 1.0:
                capture_fps = (stats.decoded_frames - last_decoded_frames) / stats_elapsed
                last_decoded_frames = stats.decoded_frames
                last_stats_time = now
            age_ms = max(0.0, now - packet.captured_at) * 1000.0
            smoking_model_name = (
                Path(pipeline.smoking_model).name
                if pipeline.smoking_model else "OpenCV fallback"
            )
            status_lines = [
                f"MODE {state.mode.value.upper()} | FACE {getattr(pipeline.face_detector, 'backend', 'off').upper()} "
                f"| SMOKE {smoking_model_name}",
                f"STREAM ONLINE | age {age_ms:.0f}ms | reconnects {stats.reconnects}",
                f"Capture {capture_fps:.1f} FPS | processing {fps:.1f} FPS | {last_processing_ms:.1f} ms",
                f"Dropped {stats.dropped_frames} | invalid {stats.invalid_frames} "
                f"| smoking confidence {state.smoking_confidence:.2f}",
            ]
            if state.mode == Mode.SMOKING:
                smoking_status = (
                    "PAUSED" if state.smoking_paused
                    else "OFF" if not state.smoking_enabled
                    else "FLAG ACTIVE" if smoking_flag
                    else "MONITORING"
                )
                face_count = (
                    len(smoking_result.face_tracks)
                    if smoking_result is not None
                    else sum(item.label == "face" for item in detections)
                )
                status_lines.append(f"SMOKING {smoking_status} | faces {face_count}")
                if smoking_result is not None:
                    confidence_by_face = {
                        item.track_id: item.confidence for item in smoking_result.face_tracks
                    }
                    for item in smoking_result.states[:2]:
                        status_lines.append(
                            f"Face {item.face_id}: flag={'YES' if item.smoking_flag else 'no'} "
                            f"hits={item.hits} det={confidence_by_face.get(item.face_id, 0.0):.2f} "
                            f"evidence={item.evidence_score:.2f} total={item.accumulated_score:.2f}"
                        )
            selected_label = (
                target_points[selected_target][0]
                if selected_target in target_points else "none"
            )
            status_lines.append(
                f"Target {selected_label} "
                f"| snapshots {snapshot_count} "
                f"| last {Path(last_snapshot).name if last_snapshot else 'none'}"
            )
            accent = (
                (0, 0, 220) if smoking_flag
                else (0, 165, 255) if state.smoking_paused or not state.smoking_enabled
                else (0, 200, 0)
            )
            if raster:
                draw_quit_smoking_overlay(frame, smoking_flag)
                draw_status_panel(
                    frame, status_lines, accent=accent,
                    accent_line=4 if state.mode == Mode.SMOKING else 0,
                    history_lines=_event_history_lines(history) if history_visible else (),
                )
            if preview_server is not None:
                boxes = [
                    {'label': d.label, 'id': str(d.track_id) if d.track_id is not None else '',
                     'bbox': list(map(int, d.bbox)), 'confidence': float(d.confidence),
                     'selected': (d.label, d.track_id) == selected_target}
                    for d in detections
                ]
                if roi_bbox is not None:
                    boxes.append({'label': 'roi', 'id': roi.tracker_id, 'status': roi_status.value,
                                  'bbox': list(map(int, roi_bbox)), 'selected': selected_target == roi_key})
                events = [{'source': 'smoking', 'face_id': s.face_id,
                           'transition': 'started' if s.smoking_flag else 'cleared'} for s, _ in state_changes]
                if interaction and 'selection' in interaction and roi_status == TrackingStatus.DETECTED:
                    events.append({'source': 'air', 'transition': 'selected', 'id': roi.tracker_id})
                if omni.selected:
                    for item in boxes:
                        item['selected'] = False
                boxes.extend(objects)
                preview_image = effects.render(packet.image, state.spectre, boxes, state.split/100)
                spatial_values = spatial.step(packet.image, state.depth_view, state.pose_enabled, state.mesh_enabled)
                depth = spatial_values.pop('depth', None)
                cloud = None
                if depth is not None and state.depth_view == 'depth':
                    preview_image = cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)
                elif depth is not None and state.depth_view == 'cloud':
                    cloud = cv2.resize(depth, (64, 48), interpolation=cv2.INTER_AREA).tolist()
                if state.anchor_text is not None:
                    spatial.anchor.pin(state.anchor_text, boxes)
                    state.anchor_text = None
                for item in objects:
                    item.pop('mask', None)
                scene = Scene.from_packet(packet, boxes, events)
                modules = pipeline.health() if hasattr(pipeline, 'health') else {}
                modules['air'] = air.lane.health()
                modules['omni'] = omni.lane.health()
                modules.update({key: lane.health() for key, lane in spatial.lanes.items()})
                modules['roi'] = roi_lane.health()
                if not roi.active:
                    modules['roi'].update(provider='off', ms=0)
                if not scene.valid(packet.sequence, time.monotonic()):
                    continue
                if roi_selection_requested and roi_bbox is not None and roi_status != TrackingStatus.LOST:
                    timeline.record(state.timeline_enabled, 'roi', 'selected', 'observed',
                                    str(roi.tracker_id), frame_id=packet.sequence)
                if omni.selected != timeline_selected:
                    if omni.selected is not None:
                        timeline.record(state.timeline_enabled, 'omni', 'selected', 'observed',
                                        str(omni.selected), frame_id=packet.sequence)
                    timeline_selected = omni.selected
                for smoking_state, _ in state_changes:
                    timeline.record(state.timeline_enabled, 'smoking',
                                    'flag_started' if smoking_state.smoking_flag else 'flag_cleared',
                                    'inferred', f'face-{smoking_state.face_id}', frame_id=packet.sequence)
                preview_server.publish(preview_image, {
                    'timeline': {'enabled': state.timeline_enabled, 'dropped': timeline.dropped,
                                 'error': timeline.error},
                    'omni_error': omni.error, 'object_id': omni.selected, 'spectre': state.spectre,
                    'split': state.split, 'omni_mode': state.omni_mode,
                    'spatial': {**spatial_values, 'cloud': cloud, 'anchor': spatial.anchor.update(boxes),
                                'errors': dict(spatial.failures)},
                    **vars(scene), 'modules': modules, 'resources': resources.sample(), 'air': interaction,
                    'requested': getattr(stream, 'requested', None), 'age_ms': round(age_ms, 2),
                    'overlays': state.overlays, 'flag': smoking_flag,
                    'state': smoking_status if state.mode == Mode.SMOKING else state.mode.value.upper(),
                    'faces': sum(d.label == 'face' for d in detections),
                    'backend': getattr(pipeline.face_detector, 'backend', 'off'), 'model': smoking_model_name,
                    'details': [line for line in status_lines if line.startswith('Face ')],
                })
            else:
                cv2.imshow(window, frame)

            if selected_target in target_points:
                _, _, (dx, dy) = target_points[selected_target]
                send_target_offset(dx, dy)
            if now - last_report >= 1.0:
                for label, center, offset in target_points.values():
                    print(
                        f"target={label} center=({center[0]},{center[1]}) "
                        f"relative_to_frame_center=({offset[0]},{offset[1]})",
                        flush=True,
                    )
                print(
                    f"performance capture_fps={capture_fps:.2f} "
                    f"processing_fps={fps:.2f} "
                    f"frame_age_ms={age_ms:.1f} "
                    f"processing_ms={last_processing_ms:.1f} "
                    f"dropped_frames={stats.dropped_frames} "
                    f"invalid_frames={stats.invalid_frames} "
                    f"reconnects={stats.reconnects}",
                    flush=True,
                )
                last_report = now

            snapshot_path = None
            if save_frame:
                filename = None
                try:
                    snapshot_dir.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
                    filename = snapshot_dir / f"snapshot_{stamp}_{packet.sequence}.jpg"
                    if cv2.imwrite(str(filename), frame):
                        snapshot_path = str(filename.resolve())
                        last_snapshot = snapshot_path
                        snapshot_count += 1
                        print(f"snapshot_saved={snapshot_path}", flush=True)
                    else:
                        print(f"snapshot_error=failed to write {filename}", flush=True)
                except (OSError, cv2.error) as error:
                    print(f"snapshot_error={error}", flush=True)
                if state.save_snapshot:
                    controls.reset_snapshot_button()
            for smoking_state, was_smoking in state_changes:
                event_detections = [
                    {
                        "label": item.label,
                        "confidence": item.confidence,
                        "bbox": item.bbox,
                        "evidence_type": item.evidence_type,
                    }
                    for item in smoking_result.detections
                    if item.face_id == smoking_state.face_id
                ]
                history.append(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        "face_id": smoking_state.face_id,
                        "smoking_flag": smoking_state.smoking_flag,
                        "transition": "started" if smoking_state.smoking_flag else "cleared",
                        "previous_flag": was_smoking,
                        "hits": smoking_state.hits,
                        "missed_frames": smoking_state.missed_frames,
                        "evidence_score": smoking_state.evidence_score,
                        "accumulated_score": smoking_state.accumulated_score,
                        "object_score": smoking_state.object_score,
                        "motion_score": smoking_state.motion_score,
                        "behavior_score": smoking_state.behavior_score,
                        "detections": event_detections,
                        "snapshot": snapshot_path,
                    }
                )
            previous_quit_flag = smoking_flag

            if preview_server is None:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    state.smoking_enabled = not state.smoking_enabled
                    cv2.setTrackbarPos("Smoking enabled 0/1", controls.WINDOW, int(state.smoking_enabled))
                elif key == ord("p"):
                    state.smoking_paused = not state.smoking_paused
                    cv2.setTrackbarPos("Pause smoking 0/1", controls.WINDOW, int(state.smoking_paused))
                elif key == ord("z"):
                    pipeline.reset_smoking_flag()
                    previous_quit_flag = False
                elif key == ord("["):
                    state.smoking_min_hits = max(1, state.smoking_min_hits - 1)
                    cv2.setTrackbarPos("Smoking hits", controls.WINDOW, state.smoking_min_hits)
                elif key == ord("]"):
                    state.smoking_min_hits = min(10, state.smoking_min_hits + 1)
                    cv2.setTrackbarPos("Smoking hits", controls.WINDOW, state.smoking_min_hits)
                elif key == ord("h"):
                    history_visible = not history_visible
                elif key == ord("t") and target_keys:
                    current = target_keys.index(selected_target) if selected_target in target_keys else -1
                    selected_target = target_keys[(current + 1) % len(target_keys)]
                if key == ord("r"):
                    if roi_lane.future is not None:
                        clear_roi()
                    roi.select(packet.image, window)
                elif key == ord("x"):
                    clear_roi()
    finally:
        try:
            stream.stop()
            air.close()
            spatial.close()
            timeline.close()
            omni.lane.close()
            roi_lane.close()
            resources.close()
            if hasattr(pipeline, 'close'):
                pipeline.close()
        finally:
            try:
                controls.close()
            finally:
                if preview_server is not None:
                    preview_server.close()
                else:
                    cv2.destroyAllWindows()


def _event_history_lines(history: SmokingEventHistory) -> list[str]:
    lines = []
    for event in history.recent():
        timestamp = str(event.get("timestamp", "unknown"))
        clock = timestamp[11:19] if len(timestamp) >= 19 else timestamp
        state = "FLAG" if event.get("smoking_flag") else "CLEAR"
        score = event.get("accumulated_score", 0.0)
        if not isinstance(score, (int, float)):
            score = 0.0
        lines.append(
            f"{clock} face {event.get('face_id', '?')} {state} "
            f"evidence {score:.2f}"
        )
    return lines


def _apply_remote_commands(
    controls: ControlPanel, commands: Queue[dict[str, object]] | None
) -> None:
    if commands is None:
        return
    while True:
        try:
            command = commands.get_nowait()
        except Empty:
            return
        try:
            controls.apply_remote_command(command)
        except ValueError as error:
            print(f"control_input_error={error}", flush=True)


def _read_control_input(commands: Queue[dict[str, object]]) -> None:
    for line in sys.stdin:
        if len(line) > 8192:
            print("control_input_error=command exceeds 8192 characters", flush=True)
            continue
        try:
            command = json.loads(line)
        except json.JSONDecodeError as error:
            print(f"control_input_error=invalid JSON: {error}", flush=True)
            continue
        if not isinstance(command, dict):
            print("control_input_error=command must be a JSON object", flush=True)
            continue
        commands.put(command)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--mode", choices=[mode.value for mode in Mode], default=None)
    parser.add_argument("--smoking-model", default=None, help="Optional fine-tuned smoking/cigarette YOLO weights")
    parser.add_argument("--face-backend", choices=["haar", "yunet"], default=None)
    parser.add_argument(
        "--yunet-model",
        type=Path,
        default=None,
        help="YuNet face model used when --face-backend yunet",
    )
    parser.add_argument(
        "--smoking-confidence",
        "--confidence",
        dest="smoking_confidence",
        type=float,
        default=None,
        help="Smoking-model confidence threshold",
    )
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument(
        "--control-stdin",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--web-preview",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    config = load_config(args.config)
    snapshot_dir = args.snapshot_dir or Path(config.snapshot_dir)
    remote_commands = Queue[dict[str, object]](maxsize=32) if args.control_stdin else None
    if remote_commands is not None:
        threading.Thread(
            target=_read_control_input,
            args=(remote_commands,),
            name="sight-web-controls",
            daemon=True,
        ).start()
    mode = Mode(args.mode or config.mode)
    smoking_confidence = (
        args.smoking_confidence
        if args.smoking_confidence is not None
        else config.smoking_confidence
    )
    smoking_model = args.smoking_model if args.smoking_model is not None else config.smoking_model
    face_backend = args.face_backend or config.face_backend
    yunet_model = args.yunet_model or Path(config.yunet_model)
    stream = CameraStream(
        config.stream.index if args.camera is None else args.camera,
        width=config.stream.width, height=config.stream.height, fps=config.stream.fps,
        reconnect_delay=config.stream.reconnect_delay,
    )
    pipeline = DetectionPipeline(
        smoking_model=smoking_model,
        smoking_confidence=smoking_confidence,
        face_backend=face_backend,
        yunet_model=yunet_model,
        face_detection_interval=config.face_detection_interval,
        smoking_detection_interval=config.smoking_detection_interval,
    )
    if mode == Mode.SMOKING:
        pipeline._get_smoking_detector()
    run_preview(stream, pipeline, mode, snapshot_dir, remote_commands, web_preview=args.web_preview)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
