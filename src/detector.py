"""Face detection and MobileNetV2 ONNX mask classification inference engine."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np

from src.features import extract_face_features


@dataclass
class FaceDetectionResult:
    """Prediction output for a single detected face region."""

    face_id: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    face_confidence: float
    label: str  # "MASK" or "NO MASK"
    mask_probability: float
    no_mask_probability: float
    confidence: float
    status: str  # "mask" or "no_mask"
    low_confidence: bool
    source: str  # "YuNet" or "Full ROI Fallback"


@dataclass
class DetectionResponse:
    """Annotated image and structured per-face results."""

    annotated_rgb: np.ndarray
    detections: list[FaceDetectionResult]
    num_faces: int
    masked_count: int
    unmasked_count: int
    low_confidence_count: int
    inference_ms: float


class MaskDetectorEngine:
    """Combines OpenCV YuNet face detection with a MobileNetV2 ONNX mask classifier."""

    def __init__(
        self,
        model_path: Path,
        yunet_path: Path,
        metadata_path: Path | None = None,
        face_score_threshold: float = 0.45,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model file not found at {model_path}."
            )
        if not yunet_path.exists():
            raise FileNotFoundError(
                f"YuNet face detector ONNX file not found at {yunet_path}."
            )

        self.model_path = model_path
        self.yunet_path = yunet_path
        self.face_score_threshold = face_score_threshold
        self.is_onnx = model_path.suffix.lower() == ".onnx"

        if self.is_onnx:
            self.onnx_net = cv2.dnn.readNetFromONNX(str(model_path))
            self.classifier = None
        else:
            self.onnx_net = None
            self.classifier = joblib.load(model_path)
            if hasattr(self.classifier, "named_steps") and "classifier" in self.classifier.named_steps:
                inner_clf = self.classifier.named_steps["classifier"]
                if hasattr(inner_clf, "n_jobs"):
                    inner_clf.n_jobs = 1
            elif hasattr(self.classifier, "n_jobs"):
                self.classifier.n_jobs = 1

        self.metadata: dict = {}
        if metadata_path and metadata_path.exists():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        self._face_detector = cv2.FaceDetectorYN.create(
            str(self.yunet_path),
            "",
            (320, 320),
            score_threshold=self.face_score_threshold,
            nms_threshold=0.3,
            top_k=5000,
        )
        self._last_input_size: tuple[int, int] | None = None

    def _detect_faces_yunet(
        self,
        rgb_image: np.ndarray,
        score_threshold: float,
        retry_with_padding: bool = True,
    ) -> list[tuple[int, int, int, int, float]]:
        """Detect face bounding boxes (x1, y1, x2, y2, score) using YuNet."""
        h, w = rgb_image.shape[:2]
        bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

        self._face_detector.setScoreThreshold(score_threshold)
        if self._last_input_size != (w, h):
            self._face_detector.setInputSize((w, h))
            self._last_input_size = (w, h)
        _, faces = self._face_detector.detect(bgr)

        pad_x, pad_y = 0, 0
        if retry_with_padding and (faces is None or len(faces) == 0):
            pad_x = max(16, int(w * 0.15))
            pad_y = max(16, int(h * 0.15))
            padded = cv2.copyMakeBorder(
                bgr, pad_y, pad_y, pad_x, pad_x, borderType=cv2.BORDER_REPLICATE
            )
            ph, pw = padded.shape[:2]
            self._face_detector.setInputSize((pw, ph))
            self._last_input_size = (pw, ph)
            _, faces = self._face_detector.detect(padded)

        if faces is None or len(faces) == 0:
            return []

        boxes: list[tuple[int, int, int, int, float]] = []
        for row in faces:
            fx, fy, fw, fh = row[:4]
            score = float(row[14])
            pad_w = int(round(fw * 0.04))
            pad_h = int(round(fh * 0.04))
            x1 = max(0, int(round(fx - pad_x)) - pad_w)
            y1 = max(0, int(round(fy - pad_y)) - pad_h)
            x2 = min(w, int(round(fx - pad_x + fw)) + pad_w)
            y2 = min(h, int(round(fy - pad_y + fh)) + pad_h)

            if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                boxes.append((x1, y1, x2, y2, score))

        return boxes

    def _predict_rois(self, rgb_image: np.ndarray, face_boxes: list[tuple[int, int, int, int, float]]) -> np.ndarray:
        """Predict [no_mask_prob, mask_prob] for each face ROI."""
        if self.is_onnx and self.onnx_net is not None:
            probs_list: list[np.ndarray] = []
            for x1, y1, x2, y2, _ in face_boxes:
                roi = rgb_image[y1:y2, x1:x2]
                resized = cv2.resize(roi, (224, 224), interpolation=cv2.INTER_AREA)
                blob = cv2.dnn.blobFromImage(
                    resized,
                    scalefactor=1.0,
                    size=(224, 224),
                    mean=(0.0, 0.0, 0.0),
                    swapRB=False,
                    crop=False,
                )
                self.onnx_net.setInput(blob)
                probs = self.onnx_net.forward()[0]
                probs_list.append(probs)
            return np.vstack(probs_list)

        feature_rows = [
            extract_face_features(rgb_image[y1:y2, x1:x2])
            for (x1, y1, x2, y2, _) in face_boxes
        ]
        X_batch = np.vstack(feature_rows)
        return self.classifier.predict_proba(X_batch)

    def predict_image(
        self,
        rgb_image: np.ndarray,
        confidence_threshold: float = 0.60,
        face_score_threshold: float = 0.45,
        fallback_full_roi: bool = False,
        retry_with_padding: bool = True,
        max_dim: int = 1280,
    ) -> DetectionResponse:
        """Detect faces in an RGB image and classify each as MASK or NO MASK."""
        t_start = time.perf_counter()

        if rgb_image is None or rgb_image.size == 0:
            raise ValueError("Input image is empty.")

        if rgb_image.ndim == 2:
            rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_GRAY2RGB)
        elif rgb_image.shape[2] == 4:
            rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGBA2RGB)

        h, w = rgb_image.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            rgb_image = cv2.resize(
                rgb_image,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            h, w = rgb_image.shape[:2]

        annotated = rgb_image.copy()

        face_boxes = self._detect_faces_yunet(
            rgb_image,
            score_threshold=face_score_threshold,
            retry_with_padding=retry_with_padding,
        )
        source = "YuNet"

        if not face_boxes and fallback_full_roi:
            face_boxes = [(0, 0, w, h, 1.0)]
            source = "Full ROI Fallback"

        detections: list[FaceDetectionResult] = []
        masked_count = 0
        unmasked_count = 0
        low_confidence_count = 0

        if face_boxes:
            probs_batch = self._predict_rois(rgb_image, face_boxes)

            for idx, ((x1, y1, x2, y2, face_score), probs) in enumerate(
                zip(face_boxes, probs_batch), start=1
            ):
                no_mask_prob = float(probs[0])
                mask_prob = float(probs[1])

                if mask_prob >= no_mask_prob:
                    label = "MASK"
                    status = "mask"
                    top_prob = mask_prob
                    color = (16, 185, 129)  # Green for MASK
                    masked_count += 1
                else:
                    label = "NO MASK"
                    status = "no_mask"
                    top_prob = no_mask_prob
                    color = (239, 68, 68)  # Red for NO MASK
                    unmasked_count += 1

                low_conf = top_prob < confidence_threshold
                if low_conf:
                    low_confidence_count += 1

                detections.append(
                    FaceDetectionResult(
                        face_id=idx,
                        bbox=(x1, y1, x2, y2),
                        face_confidence=face_score,
                        label=label,
                        mask_probability=mask_prob,
                        no_mask_probability=no_mask_prob,
                        confidence=top_prob,
                        status=status,
                        low_confidence=low_conf,
                        source=source,
                    )
                )

                thickness = max(2, int(round(min(w, h) / 220)))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

                caption = f"{label} ({top_prob * 100:.1f}%)"
                font_scale = max(0.48, min(0.85, (x2 - x1) / 220.0))
                font_thick = max(1, int(round(font_scale * 2)))
                (tw, th), baseline = cv2.getTextSize(
                    caption, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick
                )

                pill_y1 = max(0, y1 - th - baseline - 10)
                pill_y2 = pill_y1 + th + baseline + 10
                pill_x2 = min(w, x1 + tw + 14)

                cv2.rectangle(annotated, (x1, pill_y1), (pill_x2, pill_y2), color, -1)
                cv2.putText(
                    annotated,
                    caption,
                    (x1 + 7, pill_y2 - baseline - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    font_thick,
                    cv2.LINE_AA,
                )

        inference_ms = (time.perf_counter() - t_start) * 1000.0
        return DetectionResponse(
            annotated_rgb=annotated,
            detections=detections,
            num_faces=len(detections),
            masked_count=masked_count,
            unmasked_count=unmasked_count,
            low_confidence_count=low_confidence_count,
            inference_ms=inference_ms,
        )
