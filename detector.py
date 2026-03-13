import cv2
import numpy as np
from ultralytics import YOLO
from dataclasses import dataclass, field
from typing import List, Tuple
import time
from collections import deque
import threading
import os
import hashlib
from pathlib import Path

import pygame
from gtts import gTTS


# ─────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────

@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]
    label: str
    confidence: float
    center: Tuple[int, int] = field(init=False)

    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        self.center = ((x1 + x2) // 2, (y1 + y2) // 2)


@dataclass
class PersonStatus:
    person: Detection
    has_helmet: bool
    has_vest: bool
    has_mask: bool
    in_zone: bool
    near_vehicle: bool
    violations: List[str] = field(default_factory=list)

    @property
    def is_compliant(self):
        return self.has_helmet and self.has_vest and not self.in_zone


@dataclass
class FrameResult:
    frame: np.ndarray
    persons: List[PersonStatus]
    alerts: List[str]
    fps: float
    violation_count: int
    safe_count: int
    zone_intrusion_count: int

    @property
    def total_workers(self):
        return len(self.persons)


# ─────────────────────────────────────────
# Voice Alert System — Zone Intrusion Only
# ─────────────────────────────────────────

class VoiceAlert:
    """
    Plays a spoken zone-intrusion warning via gTTS + pygame.
    Only fires when a worker enters the restricted zone, with a
    configurable repeat interval to prevent spamming.
    """

    ZONE_MESSAGE = "Alert! Unauthorized entry into restricted zone. Please leave immediately."

    def __init__(self, volume: float = 1.0, repeat_interval: int = 10):
        self.repeat_interval = repeat_interval   # seconds between repeated alerts
        self.last_spoken     = 0                 # unix timestamp of last playback
        self.speaking        = False
        self._queue          = []
        self._lock           = threading.Lock()
        self._volume         = volume
        self._enabled        = True              # live on/off toggle

        # Audio cache — avoid regenerating on every run
        self._cache_dir  = Path("voice_cache")
        self._cache_dir.mkdir(exist_ok=True)
        self._audio_path = self._generate_audio()

        # Init pygame mixer
        pygame.mixer.init()
        pygame.mixer.music.set_volume(volume)

        # Background speaker thread (daemon — exits with main process)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._speaker_loop, daemon=True)
        self._thread.start()
        print("✅ Zone voice alert ready (gTTS + pygame)")

    # ── Audio generation ──────────────────────────────────────────────────────

    def _generate_audio(self) -> str:
        """Generate and cache the zone-alert MP3. Returns path, or '' on error."""
        filename = self._cache_dir / f"{hashlib.md5(self.ZONE_MESSAGE.encode()).hexdigest()}.mp3"
        if not filename.exists():
            print("🎙️ Generating zone alert audio...")
            try:
                tts = gTTS(text=self.ZONE_MESSAGE, lang='en', slow=False)
                tts.save(str(filename))
                print(f"✅ Audio saved: {filename}")
            except Exception as e:
                print(f"⚠️ gTTS error: {e}")
                return ""
        return str(filename)

    # ── Speaker loop (runs in background thread) ──────────────────────────────

    def _speaker_loop(self):
        while not self._stop_event.is_set():
            if self._queue and self._enabled:
                with self._lock:
                    self._queue.pop(0)
                if self._audio_path and os.path.exists(self._audio_path):
                    try:
                        self.speaking = True
                        pygame.mixer.music.load(self._audio_path)
                        pygame.mixer.music.play()
                        while pygame.mixer.music.get_busy():
                            time.sleep(0.05)
                    except Exception as e:
                        print(f"⚠️ Playback error: {e}")
                    finally:
                        self.speaking = False
            elif self._queue and not self._enabled:
                # Voice disabled mid-queue — flush silently
                with self._lock:
                    self._queue.clear()
            else:
                time.sleep(0.05)

    # ── Public API ────────────────────────────────────────────────────────────

    def trigger_zone_alert(self):
        """Call every frame a zone intrusion is active. Respects repeat_interval."""
        if not self._enabled:
            return
        now = time.time()
        if now - self.last_spoken < self.repeat_interval:
            return  # still in cooldown
        self.last_spoken = now
        with self._lock:
            if len(self._queue) == 0:   # don't stack duplicate alerts
                self._queue.append("ZONE")
        print(f"🔊 Zone alert triggered (next in {self.repeat_interval}s)")

    def enable(self):
        """Instantly enable voice alerts."""
        self._enabled = True
        print("🔊 Voice alerts ENABLED")

    def disable(self):
        """Instantly disable voice + stop any active playback."""
        self._enabled = False
        with self._lock:
            self._queue.clear()
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass
        self.speaking = False
        print("🔇 Voice alerts DISABLED")

    def set_repeat_interval(self, seconds: int):
        """Update repeat interval live (e.g. from sidebar slider)."""
        self.repeat_interval = seconds
        print(f"⏱️ Zone alert interval set to {seconds}s")

    def set_volume(self, volume: float):
        """Update playback volume live."""
        self._volume = volume
        try:
            pygame.mixer.music.set_volume(volume)
        except Exception:
            pass

    def update_rate(self, rate: int):
        """No-op kept for API compatibility."""
        pass


# ─────────────────────────────────────────
# SafeSight Detector
# ─────────────────────────────────────────

class SafeSightDetector:

    PERSON_CLASSES    = {'Person'}
    HELMET_CLASSES    = {'Hardhat'}
    NO_HELMET_CLASSES = {'NO-Hardhat'}
    MASK_CLASSES      = {'Mask'}
    NO_MASK_CLASSES   = {'NO-Mask'}
    VEST_CLASSES      = {'Safety Vest'}
    NO_VEST_CLASSES   = {'NO-Safety Vest'}
    CONE_CLASSES      = {'Safety Cone'}
    VEHICLE_CLASSES   = {'vehicle'}
    MACHINERY_CLASSES = {'machinery'}

    CLASS_COLORS = {
        "Person":         (255, 105, 180),   # pink
        "Hardhat":        (  0, 255,   0),   # green  — compliant ✅
        "NO-Hardhat":     (  0,   0, 255),   # blue   — violation
        "Mask":           (  0, 255,   0),   # green
        "NO-Mask":        (  0, 100, 255),   # blue
        "Safety Vest":    (  0, 255, 255),   # cyan
        "NO-Safety Vest": (255,   0,   0),   # red    — violation
        "Safety Cone":    (  0, 165, 255),   # orange
        "vehicle":        (255,   0, 255),   # magenta
        "machinery":      (150,   0, 255),   # purple
    }

    def __init__(self, model_path: str, conf_threshold: float = 0.35, enable_voice: bool = True):
        print("Loading SafeSight model...")

        self.model = YOLO(model_path)
        self.conf  = conf_threshold

        self.zone_polygon = None
        self.fps_buffer   = deque(maxlen=30)
        self.last_time    = time.time()

        # Voice alert — always instantiated so it can be toggled live;
        # pass enable_voice=False to start silent.
        self.voice_enabled = enable_voice
        self.voice = VoiceAlert(volume=1.0, repeat_interval=10) if enable_voice else None

        if not enable_voice and self.voice:
            self.voice.disable()

        print("✅ Model loaded | classes:", list(self.model.names.values()))


    # ─────────────────────────────────────
    # FPS
    # ─────────────────────────────────────

    def _fps(self) -> float:
        now = time.time()
        fps = 1 / (now - self.last_time + 1e-6)
        self.last_time = now
        self.fps_buffer.append(fps)
        return sum(self.fps_buffer) / len(self.fps_buffer)


    # ─────────────────────────────────────
    # IOU
    # ─────────────────────────────────────

    def _iou(self, b1, b2) -> float:
        xa    = max(b1[0], b2[0])
        ya    = max(b1[1], b2[1])
        xb    = min(b1[2], b2[2])
        yb    = min(b1[3], b2[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        if inter == 0:
            return 0.0
        area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        return inter / (area1 + area2 - inter + 1e-6)


    # ─────────────────────────────────────
    # Zone
    # ─────────────────────────────────────

    def set_zone(self, points):
        self.zone_polygon = np.array(points, dtype=np.int32)

    def _in_zone(self, point) -> bool:
        if self.zone_polygon is None:
            return False
        return cv2.pointPolygonTest(self.zone_polygon, point, False) >= 0


    # ─────────────────────────────────────
    # Parse YOLO detections into buckets
    # ─────────────────────────────────────

    def _parse(self, results) -> dict:
        buckets = {
            "persons":    [],
            "helmets":    [],
            "no_helmets": [],
            "masks":      [],
            "no_masks":   [],
            "vests":      [],
            "no_vests":   [],
            "cones":      [],
            "vehicles":   [],
            "machinery":  [],
        }

        for box in results.boxes:
            label           = self.model.names[int(box.cls[0])]
            conf            = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            det             = Detection((x1, y1, x2, y2), label, conf)

            if   label in self.PERSON_CLASSES:    buckets["persons"].append(det)
            elif label in self.HELMET_CLASSES:    buckets["helmets"].append(det)
            elif label in self.NO_HELMET_CLASSES: buckets["no_helmets"].append(det)
            elif label in self.MASK_CLASSES:      buckets["masks"].append(det)
            elif label in self.NO_MASK_CLASSES:   buckets["no_masks"].append(det)
            elif label in self.VEST_CLASSES:      buckets["vests"].append(det)
            elif label in self.NO_VEST_CLASSES:   buckets["no_vests"].append(det)
            elif label in self.CONE_CLASSES:      buckets["cones"].append(det)
            elif label in self.VEHICLE_CLASSES:   buckets["vehicles"].append(det)
            elif label in self.MACHINERY_CLASSES: buckets["machinery"].append(det)

        return buckets


    # ─────────────────────────────────────
    # PPE Compliance check per person
    # ─────────────────────────────────────

    def _check_person(self, person: Detection, buckets: dict) -> PersonStatus:
        p = person.bbox

        helmet = any(self._iou(p, h.bbox) > 0.05 for h in buckets["helmets"])
        vest   = any(self._iou(p, v.bbox) > 0.05 for v in buckets["vests"])
        mask   = any(self._iou(p, m.bbox) > 0.05 for m in buckets["masks"])

        # Negative detections override positives
        if any(self._iou(p, h.bbox) > 0.05 for h in buckets["no_helmets"]): helmet = False
        if any(self._iou(p, v.bbox) > 0.05 for v in buckets["no_vests"]):   vest   = False
        if any(self._iou(p, m.bbox) > 0.05 for m in buckets["no_masks"]):   mask   = False

        in_zone      = self._in_zone(person.center)
        near_vehicle = any(self._iou(p, v.bbox) > 0.05 for v in buckets["vehicles"])

        violations = []
        if not helmet:   violations.append("NO HELMET")
        if not vest:     violations.append("NO VEST")
        if not mask:     violations.append("NO MASK")
        if in_zone:      violations.append("ZONE INTRUSION")
        if near_vehicle: violations.append("VEHICLE NEARBY")

        return PersonStatus(person, helmet, vest, mask, in_zone, near_vehicle, violations)


    # ─────────────────────────────────────
    # Drawing helpers
    # ─────────────────────────────────────

    def _draw_boxes(self, frame: np.ndarray, buckets: dict) -> np.ndarray:
        # Draw restricted zone overlay
        if self.zone_polygon is not None and len(self.zone_polygon) >= 3:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [self.zone_polygon], (0, 0, 255))
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
            cv2.polylines(frame, [self.zone_polygon], True, (0, 0, 255), 2)
            cx = int(self.zone_polygon[:, 0].mean())
            cy = int(self.zone_polygon[:, 1].mean())
            cv2.putText(
                frame, "RESTRICTED ZONE", (cx - 80, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
            )

        # Draw bounding boxes + labels for all detections
        for key in buckets:
            for det in buckets[key]:
                x1, y1, x2, y2 = det.bbox
                color = self.CLASS_COLORS.get(det.label, (255, 255, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"{det.label} {det.confidence:.2f}",
                    (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 2,
                )
        return frame

    def _draw_voice_indicator(self, frame: np.ndarray) -> np.ndarray:
        """Show a MIC indicator in the top-right corner while voice is speaking."""
        if self.voice and self.voice.speaking:
            h, w = frame.shape[:2]
            cv2.circle(frame, (w - 30, 30), 14, (0, 200, 255), -1)
            cv2.putText(
                frame, "MIC", (w - 46, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1,
            )
        return frame


    # ─────────────────────────────────────
    # Main processing pipeline
    # ─────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        fps     = self._fps()
        results = self.model.predict(frame, conf=self.conf, imgsz=640, verbose=False)[0]

        buckets = self._parse(results)
        persons = [self._check_person(p, buckets) for p in buckets["persons"]]

        alerts                  = []
        ts                      = time.strftime("%H:%M:%S")
        zone_intrusion_detected = False

        for p in persons:
            for v in p.violations:
                alerts.append(f"[{ts}] {v}")
            if p.in_zone:
                zone_intrusion_detected = True

        # Trigger voice ONLY for zone intrusions (respects cooldown internally)
        if self.voice_enabled and self.voice and zone_intrusion_detected:
            self.voice.trigger_zone_alert()

        annotated = self._draw_boxes(frame.copy(), buckets)
        annotated = self._draw_voice_indicator(annotated)

        return FrameResult(
            annotated,
            persons,
            alerts,
            fps,
            sum(not p.is_compliant for p in persons),
            sum(p.is_compliant     for p in persons),
            sum(p.in_zone          for p in persons),
        )