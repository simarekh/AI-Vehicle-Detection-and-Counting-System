from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dashboard_utils import (  # noqa: E402
    frame_timestamp_seconds,
    is_allowed_crossing,
    resolve_project_path,
    vehicle_display_name,
)


MODEL_PATH = resolve_project_path("runs/detect/models/vehicle_detector-4/weights/best.pt")
RAW_VIDEOS_DIR = resolve_project_path("data/raw_videos")
TRACKER = "bytetrack.yaml"
VEHICLE_CLASSES = ("Cars", "Buses", "Trucks", "Motorcycles")


st.set_page_config(
    page_title="Ai Vehicle Intelligence",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #07111f; color: #dce8f5; }
    section[data-testid="stSidebar"] { background: #0a1728; border-right: 1px solid #163451; }
    .block-container { padding-top: 1.8rem; }
    h1, h2, h3 { color: #eef8ff; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #0d2038, #0a1829);
        border: 1px solid #183f63;
        border-radius: 14px;
        padding: 14px;
        box-shadow: 0 0 18px rgba(0, 229, 255, 0.06);
    }
    [data-testid="stMetricLabel"] { color: #87a8c4; }
    [data-testid="stMetricValue"] { color: #59f39d; }
    .brand { color: #59F39D; font-size: 1.15rem; font-weight: 800; letter-spacing: .08em; }
    .subtitle { color: #71D8EB; font-size: .78rem; letter-spacing: .12em; }
    .notice { border-left: 3px solid #59f39d; background: #0d2038; padding: 10px 14px; border-radius: 8px; }
    [data-testid="stSidebar"] { padding-top: 0.45rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { margin-bottom: 0; }
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 7px;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        width: 100%;
        border: 1px solid transparent;
        border-radius: 9px;
        padding: 9px 10px;
        margin: 0;
        color: #DCE8F4;
        background: transparent;
        transition: background 0.18s ease, border-color 0.18s ease, color 0.18s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(27, 215, 232, 0.10);
        border-color: rgba(27, 215, 232, 0.32);
        color: #DCE8F4;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(89,243,157,0.16), rgba(27,215,232,0.10));
        border-color: #59f39d;
        color: #59F39D;
        box-shadow: inset 3px 0 0 #59f39d;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
    [data-testid="stSidebar"] [role="radiogroup"] label p {
        color: inherit;
        font-weight: 650;
        letter-spacing: 0.01em;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:not(:has(input:checked)) p {
        color: #DCE8F4;
    }
    .sidebar-footer { margin-top: 1.4rem; padding-top: 0.8rem; border-top: 1px solid #163451; }
    .st-key-sidebar_clear_results {
        position: fixed;
        left: 18px;
        bottom: 18px;
        width: 285px;
        z-index: 100;
    }
    .st-key-sidebar_clear_results button {
        background: #3B1118 !important;
        color: #FCA5A5 !important;
        border: 1px solid #6B2A35 !important;
        border-radius: 8px !important;
        min-height: 38px !important;
        font-weight: 650 !important;
    }
    .st-key-sidebar_clear_results button:hover {
        background: #5A1B25 !important;
        color: #FCA5A5 !important;
        border-color: #813542 !important;
    }
    .live-count-panel [data-testid="stMetric"] {
        border: 1px solid #1bd7e8;
        background: linear-gradient(145deg, #10293d, #09202f);
        box-shadow: 0 0 16px rgba(27, 215, 232, 0.12);
    }
    .live-count-panel [data-testid="stMetricValue"] { color: #59f39d; }
    .live-count-panel [data-testid="stMetricLabel"] { color: #9eefff; }
    .new-count-status {
        border: 1px solid #59f39d;
        background: rgba(89, 243, 157, 0.10);
        color: #59f39d;
        border-radius: 8px;
        padding: 8px 12px;
        font-weight: 700;
    }
    .st-key-dashboard_clear button {
        background: #3B1118 !important;
        color: #FCA5A5 !important;
        border: 1px solid #6B2A35 !important;
        border-radius: 8px !important;
        min-height: 38px !important;
        padding: 0.35rem 0.75rem !important;
        font-weight: 600 !important;
        transition: background 0.18s ease, border-color 0.18s ease !important;
    }
    .st-key-dashboard_clear button:hover {
        background: #5A1B25 !important;
        color: #FCA5A5 !important;
        border-color: #813542 !important;
    }
    .st-key-dashboard_clear button:focus,
    .st-key-dashboard_clear button:active {
        background: #5A1B25 !important;
        color: #FCA5A5 !important;
        border-color: #813542 !important;
        box-shadow: 0 0 0 1px #813542 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def empty_counts():
    return {name: 0 for name in VEHICLE_CLASSES}


def ensure_state():
    st.session_state.setdefault("counts", empty_counts())
    st.session_state.setdefault("image_counts", empty_counts())
    st.session_state.setdefault("image_detections", [])
    st.session_state.setdefault("original_image_path", None)
    st.session_state.setdefault("annotated_image_path", None)
    st.session_state.setdefault("crossings", [])
    st.session_state.setdefault("processed_path", None)
    st.session_state.setdefault("csv_path", None)
    st.session_state.setdefault("summary", {})
    st.session_state.setdefault("clear_confirmation", False)


def cleanup_tempdir():
    tempdir = st.session_state.pop("_tempdir", None)
    if tempdir is not None:
        tempdir.cleanup()


def reset_results(clear_dashboard_upload=True):
    cleanup_tempdir()
    image_tempdir = st.session_state.pop("_image_tempdir", None)
    if image_tempdir is not None:
        image_tempdir.cleanup()
    st.session_state["processed_path"] = None
    st.session_state["csv_path"] = None
    st.session_state["original_image_path"] = None
    st.session_state["annotated_image_path"] = None
    st.session_state["image_counts"] = empty_counts()
    st.session_state["image_detections"] = []
    st.session_state["counts"] = empty_counts()
    st.session_state["crossings"] = []
    st.session_state["summary"] = {}
    if clear_dashboard_upload:
        st.session_state["dashboard_upload"] = None
    st.session_state["clear_confirmation"] = True


ensure_state()

with st.sidebar:
    st.markdown('<div class="brand" style="font-size:1.28rem;">VEHICLE // AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle" style="margin-top:3px;">AI VEHICLE DETECTION</div>', unsafe_allow_html=True)
    st.write("")
    nav_labels = [
        "▦  Dashboard",
        "◉  Vehicle Detection",
        "▥  Analytics",
        "ⓘ  About Project",
    ]
    selected_nav = st.radio(
        "Navigation",
        nav_labels,
        label_visibility="collapsed",
        key="sidebar_navigation",
    )
    page = {
        "▦  Dashboard": "Dashboard",
        "◉  Vehicle Detection": "Vehicle Detection",
        "▥  Analytics": "Analytics",
        "ⓘ  About Project": "About",
    }[selected_nav]
    st.markdown('<div class="sidebar-footer"></div>', unsafe_allow_html=True)
    if st.button(
        "Clear Results",
        use_container_width=True,
        key="sidebar_clear_results",
        help="Clear temporary uploads and detection results",
    ):
        reset_results(clear_dashboard_upload=True)
        st.rerun()


def model_available_classes(model):
    available = []
    for name in model.names.values():
        display_name = vehicle_display_name(name)
        if display_name in VEHICLE_CLASSES and display_name not in available:
            available.append(display_name)
    return available


def draw_line(frame, line_ratio, direction):
    height, width = frame.shape[:2]
    y = int(height * line_ratio)
    cv2.line(frame, (0, y), (width, y), (57, 243, 157), 3)
    cv2.putText(
        frame,
        f"COUNT LINE ({direction.upper()})",
        (12, max(28, y - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (57, 243, 157),
        2,
        cv2.LINE_AA,
    )


def write_csv(path: Path, crossings):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["track_id", "class", "confidence", "frame", "timestamp_seconds", "direction"],
        )
        writer.writeheader()
        writer.writerows(crossings)


def process_image(uploaded_file, confidence):
    if not MODEL_PATH.is_file():
        st.error(f"Model not found: {MODEL_PATH}")
        return

    try:
        old_tempdir = st.session_state.pop("_image_tempdir", None)
        if old_tempdir is not None:
            old_tempdir.cleanup()
        image_tempdir = tempfile.TemporaryDirectory(prefix="vehicle_image_")
        st.session_state["_image_tempdir"] = image_tempdir
        image_root = Path(image_tempdir.name)
        suffix = Path(uploaded_file.name).suffix.lower() or ".jpg"
        original_path = image_root / f"original{suffix}"
        original_path.write_bytes(uploaded_file.getbuffer())

        encoded = np.frombuffer(uploaded_file.getbuffer(), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            st.error("The uploaded file could not be read as an image.")
            return

        model = YOLO(str(MODEL_PATH))
        result = model.predict(image, conf=confidence, imgsz=640, verbose=False)[0]
        annotated = image.copy()
        detections = []
        counts = empty_counts()

        boxes = result.boxes
        if boxes is not None:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            confidences = boxes.conf.detach().cpu().numpy()
            for box, class_id, confidence_value in zip(xyxy, classes, confidences):
                x1, y1, x2, y2 = map(int, box)
                raw_name = str(model.names.get(int(class_id), class_id))
                display_name = vehicle_display_name(raw_name)
                if display_name in counts:
                    counts[display_name] += 1
                detections.append(
                    {
                        "class": raw_name,
                        "dashboard_label": display_name,
                        "confidence": round(float(confidence_value), 4),
                    }
                )
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 229, 255), 2)
                cv2.putText(
                    annotated,
                    f"{raw_name} {confidence_value:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (89, 243, 157),
                    2,
                    cv2.LINE_AA,
                )

        annotated_path = image_root / "annotated.png"
        if not cv2.imwrite(str(annotated_path), annotated):
            raise RuntimeError("Unable to encode the annotated image.")

        st.session_state["image_counts"] = counts
        st.session_state["image_detections"] = detections
        st.session_state["original_image_path"] = str(original_path)
        st.session_state["annotated_image_path"] = str(annotated_path)
    except Exception as exc:
        st.error(f"Image processing error: {exc}")


def process_video(input_path: Path, line_ratio, direction, confidence, frame_skip):
    cleanup_tempdir()
    tempdir = tempfile.TemporaryDirectory(prefix="vehicle_dashboard_")
    st.session_state["_tempdir"] = tempdir
    temp_root = Path(tempdir.name)

    if not MODEL_PATH.is_file():
        st.error(f"Model not found: {MODEL_PATH}")
        return

    try:
        model = YOLO(str(MODEL_PATH))
    except Exception as exc:
        st.error(f"Unable to load YOLO model: {exc}")
        return

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        capture.release()
        st.error("The uploaded file could not be opened as a video.")
        return

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0 or not height or not width:
        capture.release()
        st.error("Invalid video metadata. Please upload a valid playable video.")
        return
    fps = min(float(source_fps), 60.0)

    output_path = temp_root / "processed_video.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        st.error("Unable to initialize processed video output.")
        return

    counts = empty_counts()
    crossings = []
    counted_track_ids = set()
    previous_positions = {}
    frame_number = 0
    processed_frames = 0
    total_detections = 0
    live_panel = st.empty()
    count_status = "Detecting vehicles..."
    count_status_until = 0
    line_y = int(height * line_ratio)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    try:
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break
            frame_number += 1
            if frame_skip > 1 and (frame_number - 1) % frame_skip != 0:
                continue

            results = model.track(
                frame,
                persist=True,
                tracker=TRACKER,
                conf=confidence,
                imgsz=640,
                verbose=False,
            )
            result = results[0]
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.detach().cpu().numpy().astype(int)
                classes = boxes.cls.detach().cpu().numpy().astype(int)
                confidences = boxes.conf.detach().cpu().numpy()
                xyxy = boxes.xyxy.detach().cpu().numpy()

                for track_id, class_id, track_conf, box in zip(ids, classes, confidences, xyxy):
                    x1, y1, x2, y2 = map(int, box)
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    del cx
                    class_name = str(model.names.get(int(class_id), class_id))
                    display_name = vehicle_display_name(class_name)
                    total_detections += 1

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 229, 255), 2)
                    cv2.putText(
                        frame,
                        f"ID {track_id} | {class_name} {track_conf:.2f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (89, 243, 157),
                        2,
                        cv2.LINE_AA,
                    )

                    previous_y = previous_positions.get(int(track_id))
                    previous_positions[int(track_id)] = cy
                    if previous_y is None or int(track_id) in counted_track_ids:
                        continue

                    crossed_direction = is_allowed_crossing(
                        previous_y,
                        cy,
                        line_y,
                        direction,
                    )
                    if crossed_direction is not None and display_name in counts:
                        counted_track_ids.add(int(track_id))
                        counts[display_name] += 1
                        crossings.append(
                            {
                                "track_id": int(track_id),
                                "class": display_name,
                                "confidence": round(float(track_conf), 4),
                                "frame": frame_number,
                                "timestamp_seconds": frame_timestamp_seconds(frame_number, source_fps),
                                "direction": crossed_direction,
                            }
                        )
                        count_status = f"New {display_name[:-1] if display_name.endswith('s') else display_name} Counted"
                        count_status_until = frame_number + 15

            draw_line(frame, line_ratio, direction)
            writer.write(frame)
            processed_frames += 1

            if processed_frames % max(1, frame_skip) == 0:
                if frame_number > count_status_until:
                    count_status = "Detecting vehicles..."
                percent = min(frame_number / max(frame_count, 1), 1.0)
                with live_panel.container():
                    st.markdown('<div class="live-count-panel">', unsafe_allow_html=True)
                    live_columns = st.columns(4)
                    live_columns[0].metric("Cars Detected", counts["Cars"])
                    live_columns[1].metric("Buses Detected", counts["Buses"])
                    live_columns[2].metric("Trucks Detected", counts["Trucks"])
                    live_columns[3].metric("Total Vehicles Counted", sum(counts.values()))
                    st.markdown('</div>', unsafe_allow_html=True)
                    st.caption(f"Current frame / total frames: {frame_number:,} / {frame_count:,}")
                    st.caption(f"Frames processed: {processed_frames:,}")
                    st.progress(percent)
                    st.caption(f"{percent * 100:.1f}% completed • {count_status}")
                    if count_status.startswith("New"):
                        st.markdown(f'<div class="new-count-status">{count_status}</div>', unsafe_allow_html=True)
                    st.caption("Live detection preview")
                    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

        writer.release()
        capture.release()
        with live_panel.container():
            st.markdown('<div class="live-count-panel">', unsafe_allow_html=True)
            final_columns = st.columns(4)
            final_columns[0].metric("Cars Detected", counts["Cars"])
            final_columns[1].metric("Buses Detected", counts["Buses"])
            final_columns[2].metric("Trucks Detected", counts["Trucks"])
            final_columns[3].metric("Total Vehicles Counted", sum(counts.values()))
            st.markdown('</div>', unsafe_allow_html=True)
            st.progress(1.0)
            st.success(f"Processing complete • 100.0% • Frames processed: {processed_frames:,}")

        csv_path = temp_root / "counting_report.csv"
        write_csv(csv_path, crossings)
        st.session_state["counts"] = counts
        st.session_state["crossings"] = crossings
        st.session_state["processed_path"] = str(output_path)
        st.session_state["csv_path"] = str(csv_path)
        st.session_state["summary"] = {
            "frames": frame_number,
            "processed_frames": processed_frames,
            "detections": total_detections,
            "classes": model_available_classes(model),
        }
        st.subheader("Final Vehicle Counting Summary")
        final_summary = pd.DataFrame(
            [
                {"Vehicle class": "Cars", "Count": counts["Cars"]},
                {"Vehicle class": "Buses", "Count": counts["Buses"]},
                {"Vehicle class": "Trucks", "Count": counts["Trucks"]},
                {"Vehicle class": "Motorcycles", "Count": counts["Motorcycles"]},
                {"Vehicle class": "Total", "Count": sum(counts.values())},
            ]
        )
        st.dataframe(final_summary, use_container_width=True)
        st.bar_chart(final_summary.iloc[:-1].set_index("Vehicle class"))
    except Exception as exc:
        writer.release()
        capture.release()
        st.error(f"Processing error: {exc}")


def metric_cards(counts):
    columns = st.columns(5)
    values = [("Total", sum(counts.values()))] + list(counts.items())
    for column, (name, value) in zip(columns, values):
        column.metric(name, value)


def display_image_results(download_key="download_annotated_image"):
    metric_cards(st.session_state["image_counts"])
    st.caption(f"Total detected objects: {sum(st.session_state['image_counts'].values())}")
    original_image_path = st.session_state["original_image_path"]
    annotated_image_path = st.session_state["annotated_image_path"]
    if original_image_path and annotated_image_path:
        if Path(original_image_path).is_file() and Path(annotated_image_path).is_file():
            col_original, col_annotated = st.columns(2)
            with col_original:
                st.caption("Original image")
                st.image(original_image_path, use_container_width=True)
            with col_annotated:
                st.caption("Annotated image")
                st.image(annotated_image_path, use_container_width=True)
            st.download_button(
                "Download annotated image",
                Path(annotated_image_path).read_bytes(),
                file_name="annotated_vehicle_image.png",
                mime="image/png",
                key=download_key,
            )
            detections = st.session_state["image_detections"]
            if detections:
                st.subheader("Image detection summary")
                st.dataframe(pd.DataFrame(detections), use_container_width=True)


def display_video_results():
    processed_path = st.session_state["processed_path"]
    if processed_path and Path(processed_path).is_file():
        st.subheader("Processed video")
        st.video(processed_path)
        with open(processed_path, "rb") as video_file:
            st.download_button(
                "Download processed video",
                video_file.read(),
                file_name="processed_vehicle_video.mp4",
                mime="video/mp4",
            )
        csv_path = st.session_state["csv_path"]
        if csv_path and Path(csv_path).is_file():
            st.download_button(
                "Download counting report (CSV)",
                Path(csv_path).read_bytes(),
                file_name="vehicle_counting_report.csv",
                mime="text/csv",
            )


ensure_state()

if page == "Dashboard":
    st.title("AI Vehicle Detection Dashboard")
    if st.session_state["clear_confirmation"]:
        st.success("All results have been cleared.")
        st.session_state["clear_confirmation"] = False
    st.markdown(
        """
        <div style="border:1px solid #183f63;border-radius:16px;padding:22px;
        background:linear-gradient(145deg,#0d2038,#0a1829);text-align:center;">
        <h2 style="color:#59f39d;margin-bottom:4px;">UPLOAD PHOTO OR VIDEO</h2>
        <p style="color:#71d8eb;margin-top:0;">Analyze one JPG, JPEG, PNG, MP4, AVI, MOV or MKV file</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    dashboard_upload = st.file_uploader(
        "Upload Photo or Video",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov", "mkv"],
        key="dashboard_upload",
    )
    if dashboard_upload is not None:
        suffix = Path(dashboard_upload.name).suffix.lower()
        detected_type = "image" if suffix in {".jpg", ".jpeg", ".png"} else "video"
        st.caption(f"Detected upload type: **{detected_type}**")

    analyze_column, clear_column = st.columns([3, 1])
    with analyze_column:
        analyze_clicked = st.button("Analyze upload", type="primary", use_container_width=True, key="dashboard_analyze")
    with clear_column:
        clear_clicked = st.button("Delete / Clear Results", use_container_width=True, key="dashboard_clear")

    if clear_clicked:
        reset_results(clear_dashboard_upload=True)
        st.rerun()

    if analyze_clicked:
        if dashboard_upload is None:
            st.warning("Choose a photo or video to analyze.")
        elif not MODEL_PATH.is_file():
            st.error("Cannot process upload because the trained model is missing.")
        else:
            suffix = Path(dashboard_upload.name).suffix.lower()
            if suffix in {".jpg", ".jpeg", ".png"}:
                process_image(dashboard_upload, 0.25)
            else:
                temp_input = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                temp_input.write(dashboard_upload.getbuffer())
                temp_input.close()
                input_path = Path(temp_input.name)
                st.session_state["counts"] = empty_counts()
                st.session_state["crossings"] = []
                process_video(input_path, 0.60, "both", 0.25, 1)
                try:
                    input_path.unlink()
                except OSError:
                    pass

    if dashboard_upload is not None:
        suffix = Path(dashboard_upload.name).suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png"}:
            st.subheader("Image results")
            display_image_results("dashboard_annotated_image_download")
        else:
            st.subheader("Video results")
            display_video_results()

elif page == "Vehicle Detection":
    st.title("Vehicle Detection")
    st.caption("Run single-image inference or tracked multi-frame video analysis.")
    if not MODEL_PATH.is_file():
        st.error(f"Missing model at {MODEL_PATH}")

    image_tab, video_tab = st.tabs(["Image Detection", "Video Detection"])

    with image_tab:
        st.markdown(
            '<div class="notice">Motorcycle detection is not validated for this source dataset '
            "because representative motorcycle examples were not present.</div>",
            unsafe_allow_html=True,
        )
        uploaded_image = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            help="JPG, JPEG or PNG",
            key="image_uploader",
        )
        image_confidence = st.slider(
            "Image detection confidence", 0.10, 0.90, 0.25, 0.05, key="image_confidence"
        )

        if st.button("Run image detection", type="primary", use_container_width=True, key="run_image"):
            if uploaded_image is None:
                st.warning("Upload a JPG, JPEG or PNG image.")
            elif not MODEL_PATH.is_file():
                st.error("Cannot process the image because the trained model is missing.")
            else:
                process_image(uploaded_image, image_confidence)

        st.subheader("Image counters")
        display_image_results("vehicle_page_annotated_image_download")

    with video_tab:
        uploaded_file = st.file_uploader(
            "Upload vehicle footage",
            type=["mp4", "avi", "mov", "mkv"],
            help="The source can be an uploaded file or a video from data/raw_videos.",
            key="video_uploader",
        )

        raw_videos = sorted(RAW_VIDEOS_DIR.glob("*")) if RAW_VIDEOS_DIR.exists() else []
        raw_options = [path.name for path in raw_videos if path.is_file()]
        selected_raw = st.selectbox("Or use a project video", ["None", *raw_options], key="raw_video")
        c1, c2, c3 = st.columns(3)
        with c1:
            line_ratio = st.slider("Virtual line position", 0.10, 0.90, 0.60, 0.05)
        with c2:
            direction = st.selectbox("Counting direction", ["both", "down", "up"])
        with c3:
            confidence = st.slider("Detection confidence", 0.10, 0.90, 0.25, 0.05)
        frame_skip = st.select_slider("Process every Nth frame", options=[1, 2, 3, 5], value=1)

        if st.button("Run detection & tracking", type="primary", use_container_width=True):
            temp_input = None
            if uploaded_file is not None:
                suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
                temp_input = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                temp_input.write(uploaded_file.getbuffer())
                temp_input.close()
                input_path = Path(temp_input.name)
            elif selected_raw != "None":
                input_path = RAW_VIDEOS_DIR / selected_raw
            else:
                st.warning("Upload a video or select a project video.")
                input_path = None

            if input_path is not None:
                if not MODEL_PATH.is_file():
                    st.error("Cannot process because the trained model is missing.")
                else:
                    st.session_state["counts"] = empty_counts()
                    st.session_state["crossings"] = []
                    process_video(input_path, line_ratio, direction, confidence, frame_skip)
                    if temp_input is not None:
                        try:
                            Path(temp_input.name).unlink()
                        except OSError:
                            pass

        st.subheader("Live counters")
        metric_cards(st.session_state["counts"])

        processed_path = st.session_state["processed_path"]
        if processed_path and Path(processed_path).is_file():
            st.subheader("Processed video")
            st.video(processed_path)
            with open(processed_path, "rb") as video_file:
                st.download_button(
                    "Download processed video",
                    video_file.read(),
                    file_name="processed_vehicle_video.mp4",
                    mime="video/mp4",
                )
            csv_path = st.session_state["csv_path"]
            if csv_path and Path(csv_path).is_file():
                st.download_button(
                    "Download counting report (CSV)",
                    Path(csv_path).read_bytes(),
                    file_name="vehicle_counting_report.csv",
                    mime="text/csv",
                )

elif page == "Analytics":
    st.title("Analytics")
    counts = st.session_state["counts"]
    chart_data = pd.DataFrame({"Vehicle class": list(counts.keys()), "Unique crossings": list(counts.values())})
    st.subheader("Class-wise unique crossings")
    st.bar_chart(chart_data.set_index("Vehicle class"))
    st.subheader("Detection summary")
    summary = st.session_state["summary"]
    st.write(
        pd.DataFrame(
            [
                {"Metric": "Total unique vehicles", "Value": sum(counts.values())},
                {"Metric": "Cars", "Value": counts["Cars"]},
                {"Metric": "Buses", "Value": counts["Buses"]},
                {"Metric": "Trucks", "Value": counts["Trucks"]},
                {"Metric": "Motorcycles", "Value": counts["Motorcycles"]},
                {"Metric": "Processed frames", "Value": summary.get("processed_frames", 0)},
                {"Metric": "Detection instances", "Value": summary.get("detections", 0)},
            ]
        )
    )
    crossings = st.session_state["crossings"]
    if crossings:
        st.subheader("Crossing records")
        st.dataframe(pd.DataFrame(crossings), use_container_width=True)
    else:
        st.info("Run a detection process to generate tracking and counting records.")

elif page == "About":
    st.title("About")
    st.markdown(
        """
        This dashboard integrates the project's existing custom YOLOv8 vehicle detector and
        Ultralytics ByteTrack tracking. It does not train or replace the existing model.

        **Model classes:** `car`, `Bus`, `Truck`, `motorcycle`

        The source traffic video did not contain representative motorcycle examples.
        Motorcycle detections and counts are therefore **not validated** for this project source.
        """
    )
    st.caption(f"Model path: {MODEL_PATH}")
