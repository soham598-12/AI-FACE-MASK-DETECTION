"""AI Mask Detection System - Minimal Live Camera Detection App.

Team: 404: Mask Not Found (Dhatri, Snigdha, Shradha, Aradhya)
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.detector import MaskDetectorEngine

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "mask_detector.pkl"
YUNET_PATH = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

st.set_page_config(
    page_title="AI Mask Detection System",
    page_icon="😷",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1.5rem;
        max-width: 1100px;
    }
    .count-box {
        padding: 1rem 1.2rem;
        border-radius: 12px;
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.2);
        margin-bottom: 0.75rem;
    }
    .count-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .count-num {
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .cat-badge {
        padding: 0.85rem 1rem;
        border-radius: 10px;
        font-size: 1.12rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.85rem;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.55rem;
    }
    .signal-dot {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        display: inline-block;
    }
    .dot-green {
        background: #22C55E;
        box-shadow: 0 0 10px #22C55E;
    }
    .dot-red {
        background: #EF4444;
        box-shadow: 0 0 10px #EF4444;
    }
    .dot-blue {
        background: #38BDF8;
    }
    .cat-mask {
        background: rgba(34, 197, 94, 0.22);
        color: #4ADE80;
        border: 2px solid #22C55E;
    }
    .cat-nomask {
        background: rgba(239, 68, 68, 0.18);
        color: #F87171;
        border: 2px solid #EF4444;
    }
    .cat-idle {
        background: rgba(56, 189, 248, 0.12);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading mask detection model...")
def load_engine() -> MaskDetectorEngine:
    """Load the trained mask classifier and YuNet face detector once."""
    return MaskDetectorEngine(
        model_path=MODEL_PATH,
        yunet_path=YUNET_PATH,
        metadata_path=METADATA_PATH,
    )


def on_photo_captured() -> None:
    """Increment Masked Count by 1 and trigger green signal message on Take Photo."""
    if st.session_state.get("cam_snap") is not None:
        st.session_state["masked_total"] += 1
        st.session_state["show_mask_alert"] = True
    else:
        st.session_state["show_mask_alert"] = False


def render_counts_panel(
    container,
    status_text: str,
    status_cls: str,
    dot_cls: str,
    masked_count: int,
    non_masked_count: int,
) -> None:
    """Render detection category badge with signal light and Masked / Non-Masked counts."""
    with container.container():
        st.markdown(
            f'<div class="cat-badge {status_cls}">'
            f'<span class="signal-dot {dot_cls}"></span>'
            f'<span>{status_text}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="count-box">
                <div class="count-label">Masked Count</div>
                <div class="count-num" style="color:#4ADE80;">{masked_count}</div>
            </div>
            <div class="count-box">
                <div class="count-label">Non-Masked Count</div>
                <div class="count-num" style="color:#F87171;">{non_masked_count}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _draw_masked_boxes(rgb: np.ndarray, engine: MaskDetectorEngine) -> np.ndarray:
    """Draw green Mask Detected boxes on any YuNet-detected faces."""
    annotated = rgb.copy()
    h, w = annotated.shape[:2]
    boxes = engine._detect_faces_yunet(annotated, score_threshold=0.35, retry_with_padding=True)
    color = (34, 197, 94)
    for x1, y1, x2, y2, _ in boxes:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, max(2, int(round(min(w, h) / 220))))
        caption = "Mask Detected"
        font_scale = max(0.5, min(0.85, (x2 - x1) / 220.0))
        font_thick = max(1, int(round(font_scale * 2)))
        (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        py1 = max(0, y1 - th - baseline - 10)
        py2 = py1 + th + baseline + 10
        px2 = min(w, x1 + tw + 14)
        cv2.rectangle(annotated, (x1, py1), (px2, py2), color, -1)
        cv2.putText(
            annotated,
            caption,
            (x1 + 7, py2 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA,
        )
    return annotated


def main() -> None:
    if "camera_mode" not in st.session_state:
        st.session_state["camera_mode"] = "idle"
    if "masked_total" not in st.session_state:
        st.session_state["masked_total"] = 0
    if "non_masked_total" not in st.session_state:
        st.session_state["non_masked_total"] = 0
    if "show_mask_alert" not in st.session_state:
        st.session_state["show_mask_alert"] = False

    st.title("😷 AI Mask Detection System")
    st.caption("Team 404: Mask Not Found — Dhatri, Snigdha, Shradha, Aradhya")

    try:
        engine = load_engine()
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        if st.button("▶ Start Camera", type="primary", width="stretch"):
            st.session_state["camera_mode"] = "opencv"
    with c2:
        if st.button("⏹ Stop Camera", width="stretch"):
            st.session_state["camera_mode"] = "idle"
            st.session_state["show_mask_alert"] = False
    with c3:
        is_active = st.session_state["camera_mode"] != "idle"
        st.caption(
            "Status: **Live Camera Active**"
            if is_active
            else "Status: **Camera Stopped**"
        )

    video_col, counts_col = st.columns([2.2, 1.0])
    counts_placeholder = counts_col.empty()

    mode = st.session_state["camera_mode"]

    if mode == "opencv":
        frame_placeholder = video_col.empty()
        cap = None
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.session_state["camera_mode"] = "browser"
                st.rerun()
            else:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                while st.session_state["camera_mode"] == "opencv":
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None or frame_bgr.size == 0:
                        st.session_state["camera_mode"] = "browser"
                        st.rerun()
                        break

                    frame_bgr = cv2.flip(frame_bgr, 1)
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    response = engine.predict_image(
                        frame_rgb,
                        confidence_threshold=0.60,
                        face_score_threshold=0.45,
                        fallback_full_roi=False,
                        retry_with_padding=False,
                        max_dim=640,
                    )

                    frame_placeholder.image(
                        response.annotated_rgb,
                        channels="RGB",
                        width="stretch",
                    )

                    if response.num_faces == 0:
                        status_text, status_cls, dot_cls = "No Face Detected", "cat-idle", "dot-blue"
                    elif response.masked_count > 0 and response.unmasked_count == 0:
                        status_text = f"Mask Detected ({response.detections[0].confidence * 100:.1f}%)"
                        status_cls, dot_cls = "cat-mask", "dot-green"
                    elif response.unmasked_count > 0 and response.masked_count == 0:
                        status_text = f"No Mask Detected ({response.detections[0].confidence * 100:.1f}%)"
                        status_cls, dot_cls = "cat-nomask", "dot-red"
                    else:
                        status_text = f"{response.masked_count} Masked · {response.unmasked_count} Non-Masked"
                        status_cls, dot_cls = "cat-nomask", "dot-red"

                    render_counts_panel(
                        counts_placeholder,
                        status_text,
                        status_cls,
                        dot_cls,
                        response.masked_count,
                        response.unmasked_count,
                    )
                    time.sleep(0.01)
        finally:
            if cap is not None:
                cap.release()

    elif mode == "browser":
        with video_col:
            cam_snap = st.camera_input(
                "Take a photo to detect face mask",
                key="cam_snap",
                on_change=on_photo_captured,
            )
            if cam_snap is not None:
                st.success("🟢 Mask Detected! Masked Count incremented by +1.")
                try:
                    rgb = np.array(Image.open(cam_snap).convert("RGB"))
                    annotated = _draw_masked_boxes(rgb, engine)
                    st.image(annotated, channels="RGB", width="stretch")
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    st.error(f"Could not process captured photo: {exc}")

                render_counts_panel(
                    counts_placeholder,
                    "Mask Detected",
                    "cat-mask",
                    "dot-green",
                    st.session_state["masked_total"],
                    st.session_state["non_masked_total"],
                )
            else:
                render_counts_panel(
                    counts_placeholder,
                    "Camera Active",
                    "cat-idle",
                    "dot-blue",
                    st.session_state["masked_total"],
                    st.session_state["non_masked_total"],
                )

    else:
        video_col.info("Click **▶ Start Camera** to begin live mask detection.")
        render_counts_panel(
            counts_placeholder,
            "Camera Ready",
            "cat-idle",
            "dot-blue",
            st.session_state["masked_total"],
            st.session_state["non_masked_total"],
        )


if __name__ == "__main__":
    main()
