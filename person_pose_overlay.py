from dataclasses import dataclass
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np


__all__ = ["PersonPoseOverlay", "PersonPoseOverlayConfig"]


@dataclass
class PersonPoseOverlayConfig:
    model_path: str = "yolov8n.pt"
    pose_mode: str = "roi"
    person_conf: float = 0.35
    imgsz: int = 640
    roi_padding: float = 0.20
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class _PersonDetection:
    xyxy: Tuple[int, int, int, int]
    conf: float


class PersonPoseOverlay:
    """Draw YOLO person boxes and MediaPipe pose landmarks on BGR frames."""

    def __init__(self, config: PersonPoseOverlayConfig = None):
        self.config = config or PersonPoseOverlayConfig()
        self._validate_config()

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required. Install it with: "
                "..\\..\\Scripts\\python.exe -m pip install ultralytics"
            ) from exc

        self._model = YOLO(self.config.model_path)
        self._mp_pose = mp.solutions.pose
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._pose = self._mp_pose.Pose(
            static_image_mode=self.config.pose_mode == "roi",
            model_complexity=1,
            smooth_landmarks=self.config.pose_mode == "full",
            enable_segmentation=False,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return a copy of frame_bgr with person boxes and pose landmarks drawn."""
        self._validate_frame(frame_bgr)
        output = frame_bgr.copy()

        detections = self._detect_people(frame_bgr)

        if self.config.pose_mode == "full":
            self._draw_full_frame_pose(frame_bgr, output)
        else:
            self._draw_roi_poses(frame_bgr, output, detections)

        for detection in detections:
            self._draw_person_box(output, detection)

        return output

    def close(self) -> None:
        self._pose.close()

    def _validate_config(self) -> None:
        if self.config.pose_mode not in ("roi", "full"):
            raise ValueError("pose_mode must be 'roi' or 'full'")
        if self.config.person_conf < 0.0 or self.config.person_conf > 1.0:
            raise ValueError("person_conf must be between 0.0 and 1.0")
        if self.config.imgsz <= 0:
            raise ValueError("imgsz must be greater than 0")
        if self.config.roi_padding < 0.0:
            raise ValueError("roi_padding must be greater than or equal to 0.0")

    @staticmethod
    def _validate_frame(frame_bgr: np.ndarray) -> None:
        if frame_bgr is None:
            raise ValueError("frame_bgr must not be None")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must be a BGR image with shape HxWx3")

    def _detect_people(self, frame_bgr: np.ndarray) -> List[_PersonDetection]:
        results = self._model.predict(
            frame_bgr,
            classes=[0],
            conf=self.config.person_conf,
            imgsz=self.config.imgsz,
            verbose=False,
        )

        detections: List[_PersonDetection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        height, width = frame_bgr.shape[:2]
        for box in boxes:
            coords = box.xyxy[0].detach().cpu().numpy()
            x1, y1, x2, y2 = self._clip_box(coords, width, height)
            if x2 <= x1 or y2 <= y1:
                continue
            conf = float(box.conf[0].detach().cpu().item())
            detections.append(_PersonDetection((x1, y1, x2, y2), conf))

        return detections

    def _draw_full_frame_pose(self, frame_bgr: np.ndarray, output: np.ndarray) -> None:
        results = self._run_pose(frame_bgr)
        if not results.pose_landmarks:
            return
        self._draw_landmarks(output, results.pose_landmarks)

    def _draw_roi_poses(
        self,
        frame_bgr: np.ndarray,
        output: np.ndarray,
        detections: List[_PersonDetection],
    ) -> None:
        height, width = frame_bgr.shape[:2]
        for detection in detections:
            padded = self._pad_box(detection.xyxy, width, height)
            x1, y1, x2, y2 = padded
            if x2 <= x1 or y2 <= y1:
                continue

            crop_for_pose = frame_bgr[y1:y2, x1:x2]
            crop_to_draw = output[y1:y2, x1:x2].copy()
            results = self._run_pose(crop_for_pose)
            if not results.pose_landmarks:
                continue

            self._draw_landmarks(crop_to_draw, results.pose_landmarks)
            output[y1:y2, x1:x2] = crop_to_draw

    def _run_pose(self, image_bgr: np.ndarray):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        return self._pose.process(image_rgb)

    def _draw_landmarks(self, image_bgr: np.ndarray, landmarks) -> None:
        self._mp_drawing.draw_landmarks(
            image_bgr,
            landmarks,
            self._mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self._mp_styles.get_default_pose_landmarks_style(),
        )

    def _pad_box(
        self,
        xyxy: Tuple[int, int, int, int],
        image_width: int,
        image_height: int,
    ) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = xyxy
        box_width = x2 - x1
        box_height = y2 - y1
        pad_x = int(round(box_width * self.config.roi_padding))
        pad_y = int(round(box_height * self.config.roi_padding))
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(image_width, x2 + pad_x),
            min(image_height, y2 + pad_y),
        )

    @staticmethod
    def _clip_box(
        xyxy: np.ndarray,
        image_width: int,
        image_height: int,
    ) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = xyxy
        return (
            max(0, min(image_width, int(round(x1)))),
            max(0, min(image_height, int(round(y1)))),
            max(0, min(image_width, int(round(x2)))),
            max(0, min(image_height, int(round(y2)))),
        )

    @staticmethod
    def _draw_person_box(image_bgr: np.ndarray, detection: _PersonDetection) -> None:
        x1, y1, x2, y2 = detection.xyxy
        color = (32, 200, 32)
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 2)

        label = "person {:.2f}".format(detection.conf)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 1
        (label_width, label_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness,
        )
        text_y = max(y1, label_height + baseline + 4)
        cv2.rectangle(
            image_bgr,
            (x1, text_y - label_height - baseline - 4),
            (x1 + label_width + 6, text_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            image_bgr,
            label,
            (x1 + 3, text_y - 3),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )
