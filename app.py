"""AI Mask Detection System - Live Camera Detection App.

Team: 404: Mask Not Found (Dhatri, Snigdha, Shradha, Aradhya)
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.detector import DetectionResponse, MaskDetectorEngine

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "mask_detector.onnx"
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
    """Flag a newly captured photo so counts increment once per capture."""
    st.session_state["pending_capture"] = st.session_state.get("cam_snap") is not None


def _status_from_response(resp: DetectionResponse | None, camera_active: bool) -> tuple[str, str, str]:
    """Return (status_text, css_class, dot_class) for a real model DetectionResponse."""
    if resp is None:
        return ("Camera Active" if camera_active else "Camera Ready"), "cat-idle", "dot-blue"
    if resp.num_faces == 0:
        return "No Face Detected", "cat-idle", "dot-blue"
    if resp.masked_count > 0 and resp.unmasked_count == 0:
        conf = resp.detections[0].confidence * 100.0
        return f"Mask Detected ({conf:.1f}%)", "cat-mask", "dot-green"
    if resp.unmasked_count > 0 and resp.masked_count == 0:
        conf = resp.detections[0].confidence * 100.0
        return f"Mask Not Detected ({conf:.1f}%)", "cat-nomask", "dot-red"
    return f"{resp.masked_count} Masked · {resp.unmasked_count} Not Detected", "cat-nomask", "dot-red"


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


def main() -> None:
    if "camera_mode" not in st.session_state:
        st.session_state["camera_mode"] = "idle"
    if "masked_total" not in st.session_state:
        st.session_state["masked_total"] = 0
    if "non_masked_total" not in st.session_state:
        st.session_state["non_masked_total"] = 0
    if "pending_capture" not in st.session_state:
        st.session_state["pending_capture"] = False

    st.title("😷 AI Mask Detection System")
    st.caption(
        "Team 404: Mask Not Found — Dhatri, Snigdha, Shradha, Aradhya · "
        "Model: MobileNetV2 CNN (ONNX, 99.67% val accuracy)"
    )

    try:
        engine = load_engine()
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1.5])
    with c1:
        if st.button("▶ Start Camera", type="primary", width="stretch"):
            st.session_state["camera_mode"] = "opencv"
    with c2:
        if st.button("⏹ Stop Camera", width="stretch"):
            st.session_state["camera_mode"] = "idle"
            st.session_state["pending_capture"] = False
    with c3:
        if st.button("🔄 Reset Counts", width="stretch"):
            st.session_state["masked_total"] = 0
            st.session_state["non_masked_total"] = 0
    with c4:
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
                        confidence_threshold=0.55,
                        face_score_threshold=0.40,
                        fallback_full_roi=False,
                        retry_with_padding=False,
                        max_dim=640,
                    )

                    frame_placeholder.image(
                        response.annotated_rgb,
                        channels="RGB",
                        width="stretch",
                    )

                    status_text, status_cls, dot_cls = _status_from_response(response, camera_active=True)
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
                try:
                    rgb = np.array(Image.open(cam_snap).convert("RGB"))
                    resp = engine.predict_image(
                        rgb,
                        confidence_threshold=0.55,
                        face_score_threshold=0.35,
                        fallback_full_roi=False,
                        retry_with_padding=True,
                    )

                    if st.session_state["pending_capture"]:
                        st.session_state["pending_capture"] = False
                        st.session_state["masked_total"] += resp.masked_count
                        st.session_state["non_masked_total"] += resp.unmasked_count

                    if resp.num_faces == 0:
                        st.info("No face detected in the captured photo. Please face the camera clearly and retake.")
                    elif resp.masked_count > 0 and resp.unmasked_count == 0:
                        conf = resp.detections[0].confidence * 100.0
                        st.success(f"🟢 Mask Detected ({conf:.1f}%) — Masked Count +{resp.masked_count}")
                    elif resp.unmasked_count > 0 and resp.masked_count == 0:
                        conf = resp.detections[0].confidence * 100.0
                        st.error(f"🔴 Mask Not Detected ({conf:.1f}%) — Non-Masked Count +{resp.unmasked_count}")
                    else:
                        st.warning(
                            f"🟡 {resp.masked_count} Mask Detected · {resp.unmasked_count} Mask Not Detected"
                        )

                    st.image(resp.annotated_rgb, channels="RGB", width="stretch")

                    status_text, status_cls, dot_cls = _status_from_response(resp, camera_active=True)
                    render_counts_panel(
                        counts_placeholder,
                        status_text,
                        status_cls,
                        dot_cls,
                        st.session_state["masked_total"],
                        st.session_state["non_masked_total"],
                    )
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    st.error(f"Could not process captured photo: {exc}")
                    render_counts_panel(
                        counts_placeholder,
                        "Camera Active",
                        "cat-idle",
                        "dot-blue",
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
