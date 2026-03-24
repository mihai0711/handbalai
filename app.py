import io
import math
import tempfile
import time
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from ultralytics import YOLO

st.set_page_config(page_title="Handball Match AI Analysis", layout="wide")
st.title("Handball Match AI Analysis App")

MODEL_NAME = "yolov8x.pt"
PERSON_CLASS_ID = 0
BALL_CLASS_ID = 32
POSSESSION_DISTANCE_PX = 70
OUT_COOLDOWN_FRAMES = 15
GOAL_COOLDOWN_FRAMES = 15
PROCESS_EVERY_N_FRAMES = 1

@dataclass
class PlayerStats:
    player_id: int
    team: str = "Unknown"
    goals: int = 0
    shots: int = 0
    fouls: int = 0
    distance_m: float = 0.0

def ensure_session_defaults():
    defaults = {
        "field_polygon": [],
        "goal_rect": None,
        "analysis_results": None,
        "yolo_model": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

def save_upload_to_temp(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded_file.read())
        return tmp.name

def extract_first_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None

def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def as_pil_image(img_rgb):
    return Image.fromarray(img_rgb)

def parse_polygon_from_canvas(canvas_json):
    if not canvas_json or "objects" not in canvas_json:
        return []
    for obj in canvas_json["objects"]:
        if obj.get("type") == "polygon":
            left = obj.get("left", 0)
            top = obj.get("top", 0)
            path_offset = obj.get("pathOffset", {"x": 0, "y": 0})
            points = obj.get("points", [])
            return [
                (float(p["x"] + left - path_offset["x"]), float(p["y"] + top - path_offset["y"]))
                for p in points
            ]
    return []

def parse_rect_from_canvas(canvas_json):
    if not canvas_json or "objects" not in canvas_json:
        return None
    for obj in canvas_json["objects"]:
        if obj.get("type") == "rect":
            return {
                "x": float(obj.get("left", 0)),
                "y": float(obj.get("top", 0)),
                "w": float(obj.get("width", 0) * obj.get("scaleX", 1)),
                "h": float(obj.get("height", 0) * obj.get("scaleY", 1)),
            }
    return None

def point_inside_polygon(point, polygon):
    if len(polygon) < 3:
        return False
    return cv2.pointPolygonTest(np.array(polygon, dtype=np.int32), point, False) >= 0

def point_inside_rect(point, rect):
    if not rect:
        return False
    x, y = point
    return rect["x"] <= x <= (rect["x"] + rect["w"]) and rect["y"] <= y <= (rect["y"] + rect["h"])

def center_of_box(xyxy):
    x1, y1, x2, y2 = xyxy
    return float((x1 + x2) / 2), float((y1 + y2) / 2)

def get_model():
    if st.session_state["yolo_model"] is None:
        st.session_state["yolo_model"] = YOLO(MODEL_NAME)
    return st.session_state["yolo_model"]

def run_analysis(video_path, field_polygon, goal_rect):
    model = get_model()
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    progress_bar = st.progress(0)
    eta_placeholder = st.empty()
    stats_placeholder = st.empty()

    player_stats = {}
    events = []
    frame_idx = 0
    start_time = time.time()

    while cap.isOpened():
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx % PROCESS_EVERY_N_FRAMES != 0:
            frame_idx += 1
            continue

        results = model.track(
            source=frame_bgr,
            persist=True,
            classes=[PERSON_CLASS_ID, BALL_CLASS_ID],
            conf=0.25,
            iou=0.5,
            verbose=False,
        )
        boxes = results[0].boxes
        people, balls = [], []
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.full(len(cls), -1)
            for i in range(len(cls)):
                item = {"id": int(ids[i]), "center": center_of_box(xyxy[i])}
                if cls[i] == PERSON_CLASS_ID:
                    people.append(item)
                elif cls[i] == BALL_CLASS_ID:
                    balls.append(item)

        for p in people:
            pid = p["id"]
            if pid >= 0 and pid not in player_stats:
                player_stats[pid] = PlayerStats(player_id=pid)

        ball_center = balls[0]["center"] if balls else None
        if ball_center is not None and not point_inside_polygon(ball_center, field_polygon):
            events.append({"frame": frame_idx, "time_s": round(frame_idx / fps, 2), "event": "Out", "player_id": None})
        if ball_center is not None and point_inside_rect(ball_center, goal_rect):
            events.append({"frame": frame_idx, "time_s": round(frame_idx / fps, 2), "event": "Goal", "player_id": None})

        done = min(frame_idx + 1, max(total_frames, 1))
        progress = done / max(total_frames, 1)
        progress_bar.progress(progress)
        elapsed = time.time() - start_time
        speed_fps = done / elapsed if elapsed > 0 else 0.0
        eta_sec = max(total_frames - done, 0) / speed_fps if speed_fps > 0 else 0.0
        eta_placeholder.markdown(f"**Progres:** {progress*100:.1f}% | **Viteza:** {speed_fps:.2f} fps | **ETA:** {eta_sec:.1f}s")

        stats_df = pd.DataFrame([
            {
                "Player ID": s.player_id,
                "Team": s.team,
                "Goals": s.goals,
                "Shots": s.shots,
                "Fouls": s.fouls,
                "Distance (m)": round(s.distance_m, 2),
            }
            for s in sorted(player_stats.values(), key=lambda x: x.player_id)
        ])
        stats_placeholder.dataframe(stats_df, use_container_width=True, hide_index=True)
        frame_idx += 1

    cap.release()
    final_stats = pd.DataFrame([
        {
            "Player ID": s.player_id,
            "Team": s.team,
            "Goals": s.goals,
            "Shots": s.shots,
            "Fouls": s.fouls,
            "Distance (m)": round(s.distance_m, 2),
        }
        for s in sorted(player_stats.values(), key=lambda x: x.player_id)
    ])
    return final_stats, pd.DataFrame(events)

def excel_bytes(stats_df, events_df, field_polygon, goal_rect):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        stats_df.to_excel(writer, sheet_name="Player Stats", index=False)
        events_df.to_excel(writer, sheet_name="Events", index=False)
        pd.DataFrame({"field_polygon": [str(field_polygon)], "goal_rect": [str(goal_rect)]}).to_excel(writer, sheet_name="Calibration", index=False)
    output.seek(0)
    return output.read()

ensure_session_defaults()

st.sidebar.header("Control Panel")
uploaded_video = st.file_uploader("Upload handball match video", type=["mp4", "mov", "avi", "mkv"])

if uploaded_video is None:
    st.info("Incarca un video pentru calibrare si analiza.")
    st.stop()

video_path = save_upload_to_temp(uploaded_video)
first_frame_bgr = extract_first_frame(video_path)
if first_frame_bgr is None:
    st.error("Nu am putut citi primul frame din video.")
    st.stop()
first_frame_rgb = bgr_to_rgb(first_frame_bgr)

col1, col2 = st.columns(2)
with col1:
    st.markdown("### Field Polygon")
    poly_canvas = st_canvas(
        fill_color="rgba(255, 255, 0, 0.2)",
        stroke_width=2,
        stroke_color="#FFFF00",
        background_image=as_pil_image(first_frame_rgb),
        update_streamlit=True,
        height=first_frame_rgb.shape[0],
        width=first_frame_rgb.shape[1],
        drawing_mode="polygon",
        display_toolbar=True,
        key="polygon_canvas",
    )
with col2:
    st.markdown("### Goal Rectangle")
    rect_canvas = st_canvas(
        fill_color="rgba(0, 0, 255, 0.2)",
        stroke_width=2,
        stroke_color="#00AAFF",
        background_image=as_pil_image(first_frame_rgb),
        update_streamlit=True,
        height=first_frame_rgb.shape[0],
        width=first_frame_rgb.shape[1],
        drawing_mode="rect",
        display_toolbar=True,
        key="goal_canvas",
    )

new_polygon = parse_polygon_from_canvas(poly_canvas.json_data if poly_canvas else None)
if new_polygon:
    st.session_state["field_polygon"] = new_polygon
new_rect = parse_rect_from_canvas(rect_canvas.json_data if rect_canvas else None)
if new_rect:
    st.session_state["goal_rect"] = new_rect

field_polygon = st.session_state["field_polygon"]
goal_rect = st.session_state["goal_rect"]

if len(field_polygon) < 3 or goal_rect is None:
    st.warning("Calibrarea este incompleta. Defineste Field Polygon si Goal Rectangle.")
    st.stop()

if st.button("Start AI Analysis", type="primary"):
    with st.spinner("Rulez detectia, tracking-ul si analiza..."):
        stats_df, events_df = run_analysis(video_path, field_polygon, goal_rect)
        st.session_state["analysis_results"] = {"stats": stats_df, "events": events_df}

results = st.session_state["analysis_results"]
if results:
    st.dataframe(results["stats"], use_container_width=True, hide_index=True)
    st.dataframe(results["events"], use_container_width=True, hide_index=True)
    st.download_button(
        "Download Analysis (Excel)",
        data=excel_bytes(results["stats"], results["events"], field_polygon, goal_rect),
        file_name="handball_analysis.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
