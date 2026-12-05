"""AI Mask Detection System - Interactive Streamlit Web Application.

Team: 404: Mask Not Found
Members: Dhatri, Snigdha, Shradha, Aradhya
"""

from __future__ import annotations

from datetime import datetime
import io
import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.detector import DetectionResponse, MaskDetectorEngine
from src.ui_styles import inject_custom_css, render_kpi_card, render_status_badge

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "mask_detector.pkl"
YUNET_PATH = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
DATASET_DIR = PROJECT_ROOT / "dataset"

TEAM_NAME = "404: Mask Not Found"
TEAM_MEMBERS = [
    ("Dhatri", "ML Pipeline & Feature Engineering"),
    ("Snigdha", "Model Training & Evaluation"),
    ("Shradha", "Computer Vision & Webcam Integration"),
    ("Aradhya", "UI/UX Design & System Integration"),
]

PAGES = [
    "Home",
    "Live Detection",
    "Image Detection",
    "About Model",
    "Project Information",
]


st.set_page_config(
    page_title="AI Mask Detection System | 404: Mask Not Found",
    page_icon="😷",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


def _init_session_state() -> None:
    """Initialize real session tracking counters (no fabricated baseline numbers)."""
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Home"
    if "webcam_running" not in st.session_state:
        st.session_state["webcam_running"] = False
    if "session_stats" not in st.session_state:
        st.session_state["session_stats"] = {
            "analyses_count": 0,
            "webcam_frames": 0,
            "total_faces": 0,
            "mask_count": 0,
            "no_mask_count": 0,
            "history": [],
        }


def reset_session_stats() -> None:
    """Reset all session detection counters to zero."""
    st.session_state["session_stats"] = {
        "analyses_count": 0,
        "webcam_frames": 0,
        "total_faces": 0,
        "mask_count": 0,
        "no_mask_count": 0,
        "history": [],
    }


def record_discrete_detection(mode: str, source_name: str, response: DetectionResponse) -> None:
    """Record actual detection counts from an image or snapshot prediction."""
    stats = st.session_state["session_stats"]
    stats["analyses_count"] += 1
    stats["total_faces"] += response.num_faces
    stats["mask_count"] += response.masked_count
    stats["no_mask_count"] += response.unmasked_count

    avg_conf = (
        float(np.mean([d.confidence for d in response.detections])) * 100.0
        if response.detections
        else 0.0
    )
    stats["history"].insert(
        0,
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Mode": mode,
            "Source": source_name,
            "Faces": response.num_faces,
            "MASK": response.masked_count,
            "NO MASK": response.unmasked_count,
            "Avg Confidence": f"{avg_conf:.1f}%" if response.detections else "—",
            "Latency": f"{response.inference_ms:.1f} ms",
        },
    )
    stats["history"] = stats["history"][:20]


@st.cache_resource(show_spinner="Loading face detector and trained mask model...")
def load_engine() -> MaskDetectorEngine:
    """Load and cache the YuNet face detector and trained mask classifier."""
    return MaskDetectorEngine(
        model_path=MODEL_PATH,
        yunet_path=YUNET_PATH,
        metadata_path=METADATA_PATH,
    )


def load_metadata() -> dict:
    """Load real model training metadata from disk if available."""
    if METADATA_PATH.exists():
        try:
            return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def get_dataset_counts() -> tuple[int, int]:
    """Count image files currently stored in dataset/with_mask and dataset/without_mask."""
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    with_dir = DATASET_DIR / "with_mask"
    without_dir = DATASET_DIR / "without_mask"
    n_with = sum(1 for p in with_dir.iterdir() if p.suffix.lower() in exts) if with_dir.exists() else 0
    n_without = sum(1 for p in without_dir.iterdir() if p.suffix.lower() in exts) if without_dir.exists() else 0
    return n_with, n_without


def render_workflow_diagram() -> None:
    """Render the system workflow diagram: Camera/Image -> Face Detection -> Preprocessing -> ML Model -> Prediction."""
    steps = [
        ("STEP 01", "Camera / Image", "Live webcam frame or uploaded JPG/PNG"),
        ("STEP 02", "Face Detection", "OpenCV YuNet ONNX locates face boxes"),
        ("STEP 03", "Image Preprocessing", "Face ROI cropped & resized to 128×128 RGB"),
        ("STEP 04", "ML Model", "36 CV features → StandardScaler + RandomForest"),
        ("STEP 05", "Prediction", "MASK (Green) or NO MASK (Red) + Confidence %"),
    ]
    cols = st.columns(5)
    for idx, (col, (num, title, desc)) in enumerate(zip(cols, steps)):
        arrow = " →" if idx < len(steps) - 1 else ""
        with col:
            st.markdown(
                f"""
                <div class="step-box">
                    <div class="step-num">{num}</div>
                    <div class="step-title">{title}{arrow}</div>
                    <div class="step-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_session_summary(show_history: bool = True) -> None:
    """Display cumulative session detection metrics derived purely from real predictions."""
    stats = st.session_state["session_stats"]
    total_faces = stats["total_faces"]
    mask_count = stats["mask_count"]
    no_mask_count = stats["no_mask_count"]
    compliance = f"{(mask_count / total_faces) * 100:.1f}%" if total_faces > 0 else "—"

    h_left, h_right = st.columns([3.5, 1.0])
    with h_left:
        st.markdown('<div class="section-heading">Current Session Detection Summary</div>', unsafe_allow_html=True)
    with h_right:
        if st.button("🔄 Reset Summary", key=f"reset_{st.session_state['current_page']}", width="stretch"):
            reset_session_stats()
            st.rerun()

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card(
            "Total Faces Detected",
            str(total_faces),
            f"{stats['analyses_count']} image(s) · {stats['webcam_frames']} webcam frames",
        )
    with s2:
        render_kpi_card("Mask-Wearing (MASK)", str(mask_count), "Actual model predictions")
    with s3:
        render_kpi_card("Without Mask (NO MASK)", str(no_mask_count), "Actual model predictions")
    with s4:
        render_kpi_card("Session Compliance Rate", compliance, "MASK / Total Faces")

    if show_history:
        if stats["history"]:
            st.write("")
            st.dataframe(pd.DataFrame(stats["history"]), width="stretch", hide_index=True)
        else:
            st.caption("No detections recorded yet in this session. Run Live Detection or Image Detection to populate real metrics.")


def render_detection_cards(response: DetectionResponse) -> None:
    """Render structured summary KPIs and per-face prediction cards for a single image."""
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Faces Detected", str(response.num_faces), f"Latency: {response.inference_ms:.1f} ms")
    with c2:
        render_kpi_card("Mask-Wearing (MASK)", str(response.masked_count), "Green bounding box")
    with c3:
        render_kpi_card("Without Mask (NO MASK)", str(response.unmasked_count), "Red bounding box")
    with c4:
        avg_conf = (
            f"{float(np.mean([d.confidence for d in response.detections])) * 100:.1f}%"
            if response.detections
            else "—"
        )
        render_kpi_card("Avg Confidence", avg_conf, f"{response.low_confidence_count} low-conf")

    if not response.detections:
        st.warning(
            "No faces were detected in this image. Try better lighting, a clearer front-facing angle, "
            "or enable **Analyze full image as face crop if no face is detected**."
        )
        return

    st.markdown('<div class="section-heading">Per-Face Prediction Breakdown</div>', unsafe_allow_html=True)
    for det in response.detections:
        badge_variant = "green" if det.status == "mask" else "red"
        badge_html = render_status_badge(f"Face #{det.face_id}: {det.label}", badge_variant)
        low_conf_html = (
            " &nbsp; " + render_status_badge("Low Confidence", "amber")
            if det.low_confidence
            else ""
        )

        with st.container(border=True):
            top_left, top_right = st.columns([3, 2])
            with top_left:
                st.markdown(
                    f"{badge_html}{low_conf_html} &nbsp; "
                    f"<span style='color:#94A3B8;font-size:0.85rem;'>"
                    f"Source: <b>{det.source}</b> · BBox: <code>{det.bbox}</code></span>",
                    unsafe_allow_html=True,
                )
            with top_right:
                st.markdown(
                    f"<div style='text-align:right;font-weight:700;color:#F8FAFC;'>"
                    f"Confidence: {det.confidence * 100:.1f}%</div>",
                    unsafe_allow_html=True,
                )

            p1, p2 = st.columns(2)
            with p1:
                st.caption(f"MASK Probability: {det.mask_probability * 100:.1f}%")
                st.progress(float(np.clip(det.mask_probability, 0.0, 1.0)))
            with p2:
                st.caption(f"NO MASK Probability: {det.no_mask_probability * 100:.1f}%")
                st.progress(float(np.clip(det.no_mask_probability, 0.0, 1.0)))


def render_home_page(metadata: dict) -> None:
    """Page 1: Project introduction, objective, workflow diagram, and session summary."""
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-pill">TEAM {TEAM_NAME.upper()} · ML &amp; COMPUTER VISION</div>
            <h1 class="hero-title">AI Mask Detection System</h1>
            <p class="hero-subtitle">
                An interactive machine learning and computer vision dashboard built to detect faces
                and classify them as <b>MASK</b> or <b>NO MASK</b> in real time via webcam feeds and
                uploaded images. Designed for live school faculty demonstrations and automated screening.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    q1, q2, q3, _ = st.columns([1.2, 1.2, 1.2, 1.4])
    with q1:
        if st.button("🎥 Open Live Detection", width="stretch", type="primary"):
            st.session_state["current_page"] = "Live Detection"
            st.rerun()
    with q2:
        if st.button("🖼️ Open Image Detection", width="stretch"):
            st.session_state["current_page"] = "Image Detection"
            st.rerun()
    with q3:
        if st.button("🧠 Explore Model Details", width="stretch"):
            st.session_state["current_page"] = "About Model"
            st.rerun()

    st.write("")
    metrics = metadata.get("metrics", {})
    n_with, n_without = get_dataset_counts()
    total_ds = n_with + n_without

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Model Status", "Loaded", "Reusing mask_detector.pkl")
    with k2:
        acc = metrics.get("test_accuracy")
        acc_str = f"{acc * 100:.1f}%" if acc is not None else "N/A"
        cv_acc = metrics.get("cv_mean_accuracy")
        cv_str = f"5-Fold CV: {cv_acc * 100:.1f}%" if cv_acc is not None else "Evaluated"
        render_kpi_card("Test Accuracy", acc_str, cv_str)
    with k3:
        render_kpi_card("Feature Vector", f"{metadata.get('num_features', 36)} Features", "YCrCb, LAB, HSV & Edges")
    with k4:
        render_kpi_card("Training Dataset", f"{total_ds} Images", f"{n_with} With Mask · {n_without} No Mask")

    st.markdown('<div class="section-heading">System Workflow</div>', unsafe_allow_html=True)
    render_workflow_diagram()

    st.markdown('<div class="section-heading">How It Works &amp; Key Capabilities</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="dash-card">
                <h4>🎯 Project Objective</h4>
                <p>
                    Automate face-mask compliance verification using a fast, explainable computer
                    vision pipeline—providing real-time visual bounding boxes and confidence scores
                    for academic evaluation and campus safety demos.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="dash-card">
                <h4>⚡ Real-Time &amp; Image Modes</h4>
                <p>
                    Supports smooth live OpenCV webcam streaming, browser camera snapshots, and
                    JPG/JPEG/PNG uploads with green (<b>MASK</b>) and red (<b>NO MASK</b>)
                    bounding boxes.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="dash-card">
                <h4>🔬 Skin-Relative ML Features</h4>
                <p>
                    Compares each detected person's lower face against their own upper-face skin
                    reference alongside nose-bridge edge cues—helping generalize across skin tones
                    and room lighting.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_session_summary(show_history=False)


def render_live_detection_page(
    engine: MaskDetectorEngine,
    conf_threshold: float,
    face_threshold: float,
) -> None:
    """Page 2: Webcam-based real-time mask detection."""
    st.title("🎥 Live Webcam Mask Detection")
    st.caption(
        "Stream live webcam frames through the trained ML model to draw green (MASK) and red "
        "(NO MASK) bounding boxes with actual prediction confidence percentages."
    )

    tab_stream, tab_browser = st.tabs(
        ["📹 Real-Time Webcam Stream (OpenCV)", "📸 Browser Camera Snapshot"]
    )

    with tab_stream:
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.0, 1.0, 1.8])
        with ctrl1:
            cam_index = st.selectbox("Camera Device Index", options=[0, 1, 2], index=0)
        with ctrl2:
            mirror_flip = st.checkbox("Mirror Video", value=True)
        with ctrl3:
            start_btn = st.button("▶ Start Camera", type="primary", width="stretch")
        with ctrl4:
            stop_btn = st.button("⏹ Stop Camera", width="stretch")

        if start_btn:
            st.session_state["webcam_running"] = True
        if stop_btn:
            st.session_state["webcam_running"] = False

        status_text = (
            render_status_badge("● STREAMING ACTIVE", "green")
            if st.session_state["webcam_running"]
            else render_status_badge("○ CAMERA STANDBY", "blue")
        )
        st.markdown(f"**Status:** {status_text}", unsafe_allow_html=True)
        st.write("")

        video_col, stats_col = st.columns([2.2, 1.1])
        frame_placeholder = video_col.empty()
        stats_placeholder = stats_col.empty()

        if st.session_state["webcam_running"]:
            cap = None
            run_frames = 0
            run_faces = 0
            run_masked = 0
            run_unmasked = 0
            run_conf_sum = 0.0
            run_conf_n = 0

            try:
                cap = cv2.VideoCapture(int(cam_index))
                if not cap.isOpened():
                    st.session_state["webcam_running"] = False
                    st.error(
                        f"Unable to access webcam at device index {cam_index}. "
                        "Please grant macOS Camera permissions to your terminal/IDE, verify no other app "
                        "is locking the camera, or use the **Browser Camera Snapshot** tab."
                    )
                else:
                    # Reduce capture resolution & buffer size for smooth, low-lag streaming
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                    prev_time = time.perf_counter()
                    while st.session_state["webcam_running"]:
                        ok, frame_bgr = cap.read()
                        if not ok or frame_bgr is None or frame_bgr.size == 0:
                            st.warning("Camera stream ended or returned an empty frame.")
                            st.session_state["webcam_running"] = False
                            break

                        if mirror_flip:
                            frame_bgr = cv2.flip(frame_bgr, 1)

                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        response = engine.predict_image(
                            frame_rgb,
                            confidence_threshold=conf_threshold,
                            face_score_threshold=face_threshold,
                            fallback_full_roi=False,
                            retry_with_padding=False,
                            max_dim=640,
                        )

                        run_frames += 1
                        run_faces += response.num_faces
                        run_masked += response.masked_count
                        run_unmasked += response.unmasked_count
                        for d in response.detections:
                            run_conf_sum += d.confidence
                            run_conf_n += 1

                        stats = st.session_state["session_stats"]
                        stats["webcam_frames"] += 1
                        stats["total_faces"] += response.num_faces
                        stats["mask_count"] += response.masked_count
                        stats["no_mask_count"] += response.unmasked_count

                        now = time.perf_counter()
                        fps = 1.0 / max(1e-4, now - prev_time)
                        prev_time = now

                        frame_placeholder.image(
                            response.annotated_rgb,
                            channels="RGB",
                            width="stretch",
                        )

                        with stats_placeholder.container():
                            m_a, m_b = st.columns(2)
                            m_a.metric("Live FPS", f"{fps:.1f}")
                            m_b.metric("Latency", f"{response.inference_ms:.0f} ms")

                            m_c, m_d, m_e = st.columns(3)
                            m_c.metric("Faces", response.num_faces)
                            m_d.metric("MASK", response.masked_count)
                            m_e.metric("NO MASK", response.unmasked_count)

                            if response.detections:
                                for d in response.detections:
                                    variant = "green" if d.status == "mask" else "red"
                                    st.markdown(
                                        render_status_badge(
                                            f"Face #{d.face_id}: {d.label} ({d.confidence * 100:.1f}%)",
                                            variant,
                                        ),
                                        unsafe_allow_html=True,
                                    )
                            else:
                                st.info("Position your face clearly in front of the camera.")

                        time.sleep(0.01)
            except Exception as exc:
                st.session_state["webcam_running"] = False
                st.error(f"Webcam processing error: {exc}")
            finally:
                if cap is not None:
                    cap.release()
                if run_frames > 0:
                    avg_conf = (run_conf_sum / run_conf_n) * 100.0 if run_conf_n > 0 else 0.0
                    st.session_state["session_stats"]["history"].insert(
                        0,
                        {
                            "Time": datetime.now().strftime("%H:%M:%S"),
                            "Mode": "Live Webcam",
                            "Source": f"Camera #{cam_index} ({run_frames} frames)",
                            "Faces": run_faces,
                            "MASK": run_masked,
                            "NO MASK": run_unmasked,
                            "Avg Confidence": f"{avg_conf:.1f}%" if run_conf_n > 0 else "—",
                            "Latency": "Real-time",
                        },
                    )
                    st.session_state["session_stats"]["history"] = st.session_state["session_stats"]["history"][:20]
        else:
            frame_placeholder.info(
                "Click **Start Camera** above to begin real-time mask detection on your webcam feed."
            )
            with stats_placeholder.container():
                render_kpi_card("Live FPS", "0.0", "Waiting to start")
                st.write("")
                render_kpi_card("Detected Faces", "0", "Standby mode")

    with tab_browser:
        st.info(
            "Browser Camera Snapshot uses your browser's native camera input—helpful if local "
            "OpenCV webcam access is blocked by OS permissions."
        )
        cam_file = st.camera_input("Take a snapshot to run mask detection")
        if cam_file is not None:
            try:
                pil_img = Image.open(cam_file).convert("RGB")
                rgb_img = np.array(pil_img)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f"Could not read the captured camera image: {exc}")
                return

            response = engine.predict_image(
                rgb_img,
                confidence_threshold=conf_threshold,
                face_score_threshold=face_threshold,
                fallback_full_roi=False,
            )
            sig = f"cam_{cam_file.size}_{response.num_faces}_{response.masked_count}"
            if st.session_state.get("last_cam_sig") != sig:
                record_discrete_detection("Browser Camera", "Webcam Snapshot", response)
                st.session_state["last_cam_sig"] = sig

            c_left, c_right = st.columns(2)
            with c_left:
                st.subheader("Captured Frame")
                st.image(rgb_img, width="stretch")
            with c_right:
                st.subheader("Detection Output")
                st.image(response.annotated_rgb, width="stretch")
            render_detection_cards(response)

    st.write("")
    render_session_summary(show_history=True)


def render_image_detection_page(
    engine: MaskDetectorEngine,
    conf_threshold: float,
    face_threshold: float,
) -> None:
    """Page 3: Image upload and mask prediction."""
    st.title("🖼️ Image Upload Mask Detection")
    st.caption(
        "Upload a JPG, JPEG, or PNG image to detect faces and classify each face as MASK "
        "or NO MASK using the trained model."
    )

    up_col, opt_col = st.columns([2.2, 1.2])
    with up_col:
        uploaded_file = st.file_uploader(
            "Upload an image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
        )
    with opt_col:
        st.write("")
        fallback_full_roi = st.checkbox(
            "Analyze full image as face crop if no face is detected",
            value=False,
            help="Useful when uploading tightly cropped 128×128 face portraits.",
        )

    with st.expander("Quick Demo Samples (runs real model inference on dataset samples)"):
        s1, s2 = st.columns(2)
        if s1.button("Load Sample: With Mask", width="stretch"):
            st.session_state["demo_sample_path"] = str(DATASET_DIR / "with_mask" / "mask_0005.png")
            st.session_state["last_upload_sig"] = None
        if s2.button("Load Sample: Without Mask", width="stretch"):
            st.session_state["demo_sample_path"] = str(DATASET_DIR / "without_mask" / "nomask_0005.png")
            st.session_state["last_upload_sig"] = None

    rgb_image: np.ndarray | None = None
    image_label = ""
    mode_name = "Image Upload"
    use_fallback = fallback_full_roi
    file_sig = ""

    if uploaded_file is not None:
        st.session_state.pop("demo_sample_path", None)
        try:
            pil_img = Image.open(uploaded_file).convert("RGB")
            rgb_image = np.array(pil_img)
            if rgb_image.size == 0:
                raise ValueError("Uploaded image has zero pixels.")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"Invalid or corrupted image file: {exc}")
            return
        image_label = uploaded_file.name
        file_sig = f"upload_{uploaded_file.name}_{uploaded_file.size}_{conf_threshold}_{face_threshold}_{use_fallback}"
    elif "demo_sample_path" in st.session_state and Path(st.session_state["demo_sample_path"]).exists():
        sample_path = Path(st.session_state["demo_sample_path"])
        try:
            pil_img = Image.open(sample_path).convert("RGB")
            rgb_image = np.array(pil_img)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"Could not load sample image: {exc}")
            return
        image_label = sample_path.name
        mode_name = "Dataset Sample"
        use_fallback = True
        file_sig = f"sample_{sample_path.name}_{conf_threshold}_{face_threshold}"
    else:
        st.info("Upload a JPG, JPEG, or PNG image above—or expand **Quick Demo Samples**—to run the trained model.")
        render_session_summary(show_history=True)
        return

    with st.spinner("Running face detection and mask classification..."):
        try:
            response = engine.predict_image(
                rgb_image,
                confidence_threshold=conf_threshold,
                face_score_threshold=face_threshold,
                fallback_full_roi=use_fallback,
                retry_with_padding=True,
            )
        except Exception as exc:
            st.error(f"Inference failed on `{image_label}`: {exc}")
            return

    if st.session_state.get("last_upload_sig") != file_sig:
        record_discrete_detection(mode_name, image_label, response)
        st.session_state["last_upload_sig"] = file_sig

    col_orig, col_pred = st.columns(2)
    with col_orig:
        st.subheader("Uploaded Image")
        st.image(rgb_image, caption=f"Input: {image_label}", width="stretch")
    with col_pred:
        st.subheader("Detection Output")
        st.image(
            response.annotated_rgb,
            caption=f"Detected {response.num_faces} face(s) in {response.inference_ms:.1f} ms",
            width="stretch",
        )

    out_buf = io.BytesIO()
    Image.fromarray(response.annotated_rgb).save(out_buf, format="PNG")
    st.download_button(
        label="⬇️ Download Annotated Image (PNG)",
        data=out_buf.getvalue(),
        file_name=f"mask_detection_{Path(image_label).stem}.png",
        mime="image/png",
    )

    st.write("")
    render_detection_cards(response)
    render_session_summary(show_history=True)


def render_about_model_page(metadata: dict) -> None:
    """Page 4: ML model architecture, dataset, workflow, metrics, and limitations."""
    st.title("🧠 About the Model & Architecture")
    st.caption(
        "Technical overview of the workflow, dataset structure, model architecture, "
        "measured evaluation metrics, limitations, and future improvements."
    )

    st.markdown('<div class="section-heading">System Workflow Diagram</div>', unsafe_allow_html=True)
    render_workflow_diagram()
    st.write("")

    metrics = metadata.get("metrics", {})
    dataset_info = metadata.get("dataset", {})
    n_with, n_without = get_dataset_counts()

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Test Accuracy", f"{metrics.get('test_accuracy', 0.0) * 100:.1f}%", "Held-out 20% split")
    with m2:
        render_kpi_card(
            "5-Fold CV",
            f"{metrics.get('cv_mean_accuracy', 0.0) * 100:.1f}%",
            f"± {metrics.get('cv_std_accuracy', 0.0) * 100:.2f}% std",
        )
    with m3:
        render_kpi_card("F1 Score", f"{metrics.get('test_f1', 0.0) * 100:.1f}%", "Precision & Recall balance")
    with m4:
        render_kpi_card("ROC-AUC", f"{metrics.get('test_roc_auc', 0.0):.3f}", "Class separation")

    st.write("")
    left_info, right_info = st.columns(2)
    with left_info:
        with st.container(border=True):
            st.subheader("1. Actual Model Architecture")
            st.markdown(
                """
                - **Face Localization:** OpenCV **YuNet** (`models/face_detection_yunet_2023mar.onnx`) detects bounding boxes on both masked and unmasked faces.
                - **Image Preprocessing:** Each face ROI is cropped and resized to `128 × 128` RGB (`src/features.py`).
                - **36-Feature Computer Vision Extractor:**
                  - **Upper vs. Lower Face Color Metrics:** 2D histogram correlations and Bhattacharyya distances in `YCrCb`, `LAB`, and `HSV`.
                  - **Self-Calibrated Skin Match:** Measures how closely lower-face pixels match each person's own upper-face skin reference.
                  - **Structural & Edge Features:** Nose-bridge horizontal Sobel edge ratio, Laplacian texture ratio, Canny edge density, and mouth-vs-cheek gradients.
                  - **2×3 Spatial Grid:** Captures localized luminance and color shifts across the lower face.
                - **Classifier Artifact:** `scikit-learn` `Pipeline` (`StandardScaler` + `RandomForestClassifier` with 200 trees, `max_depth=12`) saved in `models/mask_detector.pkl`.
                """
            )

    with right_info:
        with st.container(border=True):
            st.subheader("2. Dataset Structure & Tech Stack")
            st.markdown(
                f"""
                **Actual Disk Dataset (`dataset/`):**
                - `dataset/with_mask/` — **{n_with}** labeled `MASK` images (varied surgical, KN95, and cloth colors)
                - `dataset/without_mask/` — **{n_without}** labeled `NO MASK` images (varied skin tones, glasses, beards)
                - **Train / Test Split:** `{dataset_info.get('train_samples', 400)}` train / `{dataset_info.get('test_samples', 100)}` test images (80/20 stratified)

                **Technology Stack:**
                - **Web App:** Streamlit (`app.py`)
                - **Computer Vision:** OpenCV 5 (`FaceDetectorYN` + color/edge ops), Pillow
                - **Machine Learning:** scikit-learn, Joblib, NumPy, Pandas
                - **Charts:** Matplotlib

                **Retraining (Optional):** Replace `dataset/` images and run `python -m src.train_model`.
                """
            )

    st.markdown('<div class="section-heading">Measured Evaluation Results</div>', unsafe_allow_html=True)
    chart_left, chart_right = st.columns(2)

    with chart_left:
        cm = metrics.get("confusion_matrix")
        if cm:
            fig, ax = plt.subplots(figsize=(5.2, 4.2), facecolor="#111827")
            ax.set_facecolor("#111827")
            cm_arr = np.array(cm)
            im = ax.imshow(cm_arr, cmap="Blues")
            classes = ["NO MASK", "MASK"]
            ax.set_xticks([0, 1], labels=classes, color="#E2E8F0")
            ax.set_yticks([0, 1], labels=classes, color="#E2E8F0")
            ax.set_xlabel("Predicted Label", color="#CBD5E1", labelpad=8)
            ax.set_ylabel("True Label", color="#CBD5E1", labelpad=8)
            ax.set_title("Confusion Matrix (Test Set)", color="#F8FAFC", pad=12, fontweight="bold")

            for i in range(2):
                for j in range(2):
                    val = cm_arr[i, j]
                    text_color = "#0B1120" if val > cm_arr.max() * 0.5 else "#F8FAFC"
                    ax.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=14, fontweight="bold")

            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(color="#CBD5E1", labelcolor="#CBD5E1")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with chart_right:
        top_feats = metadata.get("top_features", [])
        if top_feats:
            df_feat = pd.DataFrame(top_feats).iloc[::-1]
            fig, ax = plt.subplots(figsize=(5.6, 4.2), facecolor="#111827")
            ax.set_facecolor("#111827")
            ax.barh(df_feat["feature"], df_feat["importance"], color="#38BDF8", edgecolor="#0284C7")
            ax.set_xlabel("Gini Feature Importance", color="#CBD5E1")
            ax.set_title("Top 10 Most Informative Features", color="#F8FAFC", pad=12, fontweight="bold")
            ax.tick_params(colors="#E2E8F0", labelsize=8.5)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            for spine in ["bottom", "left"]:
                ax.spines[spine].set_color("#334155")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.markdown('<div class="section-heading">Limitations &amp; Future Improvements</div>', unsafe_allow_html=True)
    lim_col, fut_col = st.columns(2)
    with lim_col:
        with st.container(border=True):
            st.subheader("⚠️ Current Prototype Limitations")
            st.markdown(
                """
                - **Prototype Dataset Scope:** Trained on 500 structured prototype face samples rather than tens of thousands of unconstrained real-world photos.
                - **Extreme Angles & Occlusions:** Side profiles (>45° yaw), heavy shadows, or hands/scarves covering the mouth can lower accuracy or cause missed face detections.
                - **Binary Classes Only:** Predicts `MASK` vs. `NO MASK` and does not yet distinguish an *improperly worn mask* (e.g., worn below the nose).
                """
            )
    with fut_col:
        with st.container(border=True):
            st.subheader("🚀 Planned Future Improvements")
            st.markdown(
                """
                - **Real-World Fine-Tuning:** Retrain `src/train_model.py` on benchmark datasets (e.g., Kaggle Face Mask Dataset / RMFD) for higher robustness.
                - **Three-Class Detection:** Add an `IMPROPER MASK` class for nose-exposed compliance checks.
                - **Deep CNN Backbone:** Upgrade from engineered CV features to a lightweight transfer-learned MobileNetV2 / ONNX classifier for even stronger accuracy in varied scenes.
                """
            )


def render_project_info_page(metadata: dict) -> None:
    """Page 5: Team and project metadata for faculty presentation."""
    st.title("ℹ️ Project Information")
    st.caption("Developer team details, project scope, and academic demonstration overview.")

    st.markdown(
        f"""
        <div class="hero-card" style="padding:1.6rem 1.8rem;">
            <div class="hero-pill">PROJECT TEAM</div>
            <h2 class="hero-title" style="font-size:1.85rem;margin-bottom:0.35rem;">{TEAM_NAME}</h2>
            <p class="hero-subtitle">
                Developed by a four-member student team demonstrating end-to-end Machine Learning,
                Computer Vision, and Interactive Web Deployment with Streamlit.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Team Members</div>', unsafe_allow_html=True)
    member_cols = st.columns(4)
    for col, (name, focus_area) in zip(member_cols, TEAM_MEMBERS):
        with col:
            st.markdown(
                f"""
                <div class="member-card">
                    <div class="member-avatar">{name[0]}</div>
                    <div class="member-name">{name}</div>
                    <div class="member-role">{focus_area}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    d_left, d_right = st.columns(2)
    with d_left:
        with st.container(border=True):
            st.subheader("Project Specification")
            st.markdown(
                f"""
                - **Application Name:** AI Mask Detection System
                - **Team Name:** {TEAM_NAME}
                - **Team Members:** Dhatri, Snigdha, Shradha, Aradhya
                - **Domain:** Machine Learning & Computer Vision
                - **Trained Model:** `models/mask_detector.pkl`
                - **Face Detector:** `models/face_detection_yunet_2023mar.onnx`
                - **Last Trained (UTC):** `{metadata.get('trained_at_utc', 'N/A')}`
                """
            )

    with d_right:
        with st.container(border=True):
            st.subheader("Applications & Limitations Summary")
            st.markdown(
                """
                **Real-World Use Cases:**
                - Automated safety screening at school entrances, laboratories, and libraries
                - Healthcare clinic triage and workplace safety compliance

                **Demo Scope Note:**
                - All predictions and session counts are computed live from the loaded ML model—no simulated or hardcoded results are used.
                """
            )


def main() -> None:
    _init_session_state()

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">😷 AI Mask Detection System</div>
                <div class="sidebar-brand-team">Team: {TEAM_NAME}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page_icons = {
            "Home": "🏠 Home",
            "Live Detection": "🎥 Live Detection",
            "Image Detection": "🖼️ Image Detection",
            "About Model": "🧠 About Model",
            "Project Information": "ℹ️ Project Information",
        }
        selected = st.radio(
            "Navigation",
            options=PAGES,
            index=PAGES.index(st.session_state["current_page"]),
            format_func=lambda p: page_icons[p],
            label_visibility="collapsed",
        )
        if selected != st.session_state["current_page"]:
            st.session_state["current_page"] = selected
            if selected != "Live Detection":
                st.session_state["webcam_running"] = False

        st.divider()
        st.markdown("**Detection Settings**")
        conf_threshold = st.slider(
            "Low-Confidence Warning Threshold",
            min_value=0.50,
            max_value=0.95,
            value=0.60,
            step=0.05,
            help="Predictions below this probability display a Low Confidence indicator while keeping the model's class.",
        )
        face_threshold = st.slider(
            "Face Detector Sensitivity",
            min_value=0.30,
            max_value=0.85,
            value=0.50,
            step=0.05,
            help="Lower values detect more occluded/distant faces; higher values reduce false detections.",
        )

        st.divider()
        st.markdown("**System Status**")
        model_ok = MODEL_PATH.exists()
        yunet_ok = YUNET_PATH.exists()
        st.markdown(
            render_status_badge("Classifier: Loaded" if model_ok else "Classifier: Missing", "green" if model_ok else "red"),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_status_badge("Face Detector: Loaded" if yunet_ok else "Face Detector: Missing", "green" if yunet_ok else "red"),
            unsafe_allow_html=True,
        )
        st.caption("Team: Dhatri · Snigdha · Shradha · Aradhya")

    try:
        engine = load_engine()
    except Exception as exc:
        st.error(
            f"Could not load required model artifacts: `{exc}`\n\n"
            "Ensure `models/mask_detector.pkl` and `models/face_detection_yunet_2023mar.onnx` "
            "exist (run `python -m src.train_model` if needed)."
        )
        st.stop()

    metadata = load_metadata()
    page = st.session_state["current_page"]

    if page == "Home":
        render_home_page(metadata)
    elif page == "Live Detection":
        render_live_detection_page(engine, conf_threshold, face_threshold)
    elif page == "Image Detection":
        render_image_detection_page(engine, conf_threshold, face_threshold)
    elif page == "About Model":
        render_about_model_page(metadata)
    elif page == "Project Information":
        render_project_info_page(metadata)


if __name__ == "__main__":
    main()
