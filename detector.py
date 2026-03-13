import cv2
import numpy as np
from ultralytics import YOLO
from dataclasses import dataclass, field
from typing import List, Tuple
import time
from collections import deque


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
        self.center = ((x1 + x2)//2, (y1 + y2)//2)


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
# SafeSight Detector
# ─────────────────────────────────────────

class SafeSightDetector:

    PERSON_CLASSES = {'Person'}
    HELMET_CLASSES = {'Hardhat'}
    NO_HELMET_CLASSES = {'NO-Hardhat'}

    MASK_CLASSES = {'Mask'}
    NO_MASK_CLASSES = {'NO-Mask'}

    VEST_CLASSES = {'Safety Vest'}
    NO_VEST_CLASSES = {'NO-Safety Vest'}

    CONE_CLASSES = {'Safety Cone'}

    VEHICLE_CLASSES = {'vehicle'}
    MACHINERY_CLASSES = {'machinery'}

    CLASS_COLORS = {

        "Person": (255,105,180),

        "Hardhat": (255,0,0),
        "NO-Hardhat": (0,0,255),

        "Mask": (0,255,0),
        "NO-Mask": (0,100,255),

        "Safety Vest": (0,255,255),
        "NO-Safety Vest": (255,0,0),

        "Safety Cone": (0,165,255),

        "vehicle": (255,0,255),
        "machinery": (150,0,255)
    }

    def __init__(self, model_path, conf_threshold=0.35):

        print("Loading SafeSight model...")

        self.model = YOLO(model_path)
        self.conf = conf_threshold

        self.zone_polygon = None

        self.fps_buffer = deque(maxlen=30)
        self.last_time = time.time()

        print("Model classes:", self.model.names)


    # ─────────────────────────────────────
    # FPS
    # ─────────────────────────────────────

    def _fps(self):

        now = time.time()
        fps = 1/(now-self.last_time+1e-6)

        self.last_time = now
        self.fps_buffer.append(fps)

        return sum(self.fps_buffer)/len(self.fps_buffer)


    # ─────────────────────────────────────
    # IOU
    # ─────────────────────────────────────

    def _iou(self,b1,b2):

        xa=max(b1[0],b2[0])
        ya=max(b1[1],b2[1])
        xb=min(b1[2],b2[2])
        yb=min(b1[3],b2[3])

        inter=max(0,xb-xa)*max(0,yb-ya)

        if inter==0:
            return 0

        area1=(b1[2]-b1[0])*(b1[3]-b1[1])
        area2=(b2[2]-b2[0])*(b2[3]-b2[1])

        return inter/(area1+area2-inter+1e-6)


    # ─────────────────────────────────────
    # Zone
    # ─────────────────────────────────────

    def set_zone(self,points):
        self.zone_polygon=np.array(points,dtype=np.int32)

    def _in_zone(self,point):

        if self.zone_polygon is None:
            return False

        return cv2.pointPolygonTest(self.zone_polygon,point,False)>=0


    # ─────────────────────────────────────
    # Parse YOLO
    # ─────────────────────────────────────

    def _parse(self,results):

        buckets={
            "persons":[],
            "helmets":[],
            "no_helmets":[],
            "masks":[],
            "no_masks":[],
            "vests":[],
            "no_vests":[],
            "cones":[],
            "vehicles":[],
            "machinery":[]
        }

        for box in results.boxes:

            label=self.model.names[int(box.cls[0])]
            conf=float(box.conf[0])

            x1,y1,x2,y2=map(int,box.xyxy[0])

            det=Detection((x1,y1,x2,y2),label,conf)

            if label in self.PERSON_CLASSES:
                buckets["persons"].append(det)

            elif label in self.HELMET_CLASSES:
                buckets["helmets"].append(det)

            elif label in self.NO_HELMET_CLASSES:
                buckets["no_helmets"].append(det)

            elif label in self.MASK_CLASSES:
                buckets["masks"].append(det)

            elif label in self.NO_MASK_CLASSES:
                buckets["no_masks"].append(det)

            elif label in self.VEST_CLASSES:
                buckets["vests"].append(det)

            elif label in self.NO_VEST_CLASSES:
                buckets["no_vests"].append(det)

            elif label in self.CONE_CLASSES:
                buckets["cones"].append(det)

            elif label in self.VEHICLE_CLASSES:
                buckets["vehicles"].append(det)

            elif label in self.MACHINERY_CLASSES:
                buckets["machinery"].append(det)

        return buckets


    # ─────────────────────────────────────
    # PPE Compliance
    # ─────────────────────────────────────

    def _check_person(self,person,buckets):

        p=person.bbox

        helmet=any(self._iou(p,h.bbox)>0.05 for h in buckets["helmets"])
        vest=any(self._iou(p,v.bbox)>0.05 for v in buckets["vests"])
        mask=any(self._iou(p,m.bbox)>0.05 for m in buckets["masks"])

        if any(self._iou(p,h.bbox)>0.05 for h in buckets["no_helmets"]):
            helmet=False

        if any(self._iou(p,v.bbox)>0.05 for v in buckets["no_vests"]):
            vest=False

        if any(self._iou(p,m.bbox)>0.05 for m in buckets["no_masks"]):
            mask=False

        in_zone=self._in_zone(person.center)

        near_vehicle=any(self._iou(p,v.bbox)>0.05 for v in buckets["vehicles"])

        violations=[]

        if not helmet:
            violations.append("NO HELMET")

        if not vest:
            violations.append("NO VEST")

        if not mask:
            violations.append("NO MASK")

        if in_zone:
            violations.append("ZONE INTRUSION")

        if near_vehicle:
            violations.append("VEHICLE NEARBY")

        return PersonStatus(
            person,
            helmet,
            vest,
            mask,
            in_zone,
            near_vehicle,
            violations
        )


    # ─────────────────────────────────────
    # Drawing
    # ─────────────────────────────────────

    def _draw_boxes(self,frame,buckets):
        if self.zone_polygon is not None and len(self.zone_polygon) >= 3:

            overlay = frame.copy()

            cv2.fillPoly(overlay,[self.zone_polygon],(0,0,255))
            cv2.addWeighted(overlay,0.25,frame,0.75,0,frame)

            cv2.polylines(frame,[self.zone_polygon],True,(0,0,255),2)

            cx=int(self.zone_polygon[:,0].mean())
            cy=int(self.zone_polygon[:,1].mean())

            cv2.putText(
                frame,
                "RESTRICTED ZONE",
                (cx-80,cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,0,255),
                2
            )

        for key in buckets:

            for det in buckets[key]:

                x1,y1,x2,y2=det.bbox
                color=self.CLASS_COLORS.get(det.label,(255,255,255))

                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)

                label=f"{det.label} {det.confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x1,y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    2
                )

        return frame


    # ─────────────────────────────────────
    # Main Pipeline
    # ─────────────────────────────────────

    def process_frame(self,frame):

        fps=self._fps()

        results=self.model.predict(
            frame,
            conf=self.conf,
            imgsz=640,
            verbose=False
        )[0]

        buckets=self._parse(results)

        persons=[self._check_person(p,buckets) for p in buckets["persons"]]

        alerts=[]

        ts=time.strftime("%H:%M:%S")

        for p in persons:
            for v in p.violations:
                alerts.append(f"[{ts}] {v}")

        annotated=self._draw_boxes(frame.copy(),buckets)

        return FrameResult(
            annotated,
            persons,
            alerts,
            fps,
            sum(not p.is_compliant for p in persons),
            sum(p.is_compliant for p in persons),
            sum(p.in_zone for p in persons)
        )