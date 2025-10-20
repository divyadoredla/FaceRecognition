import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow warnings

import cv2
import numpy as np
import pandas as pd
import insightface
from insightface.app import FaceAnalysis
import logging
from datetime import datetime
from typing import List, Tuple, Dict
from fastapi import FastAPI, WebSocket
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import queue

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)

class DeepSortTracker:
    def __init__(self):
        self.tracks: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.track_id_counter = 0

    def update(self, detections: List[Tuple[np.ndarray, np.ndarray]]) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        tracked_objects = []
        for embedding, bbox in detections:
            self.tracks[self.track_id_counter] = (embedding, bbox)
            tracked_objects.append((self.track_id_counter, embedding, bbox))
            self.track_id_counter += 1
        return tracked_objects

class FacialRecognitionSystem:
    def __init__(self, stream_url: str, known_faces_dir: str = "known_faces", similarity_threshold: float = 0.6):
        self.stream_url = stream_url
        self.similarity_threshold = similarity_threshold
        # Initialize FaceAnalysis with buffalo_l
        model_dir = os.path.expanduser('~/.insightface/models/buffalo_l')
        logging.info(f"Loading buffalo_l model from {model_dir}")
        if not os.path.exists(model_dir) or not os.path.isfile(os.path.join(model_dir, 'det_10g.onnx')) or not os.path.isfile(os.path.join(model_dir, 'w600k_r50.onnx')):
            raise FileNotFoundError(
                f"buffalo_l model files not found in {model_dir}. "
                "Ensure det_10g.onnx and w600k_r50.onnx are placed in C:\\Users\\syeda\\.insightface\\models\\buffalo_l"
            )
        self.face_app = FaceAnalysis(
            name='buffalo_l',
            providers=['CPUExecutionProvider'],
            root=os.path.expanduser('~/.insightface')
        )
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))
        logging.info("FaceAnalysis initialized successfully")
        self.tracker = DeepSortTracker()
        self.alert_queue = queue.Queue()
        self.log_df = pd.DataFrame(columns=["timestamp", "track_id", "status", "details"])
        self.running = False
        self.cap = None
        self.authorized_personnel = self.load_known_faces(known_faces_dir)

    def load_known_faces(self, known_faces_dir: str) -> Dict[str, np.ndarray]:
        """Load face images from known_faces folder and generate embeddings."""
        authorized_personnel = {}
        if not os.path.exists(known_faces_dir):
            logging.warning(f"Directory {known_faces_dir} not found. No authorized personnel loaded.")
            return authorized_personnel

        for filename in os.listdir(known_faces_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                try:
                    img_path = os.path.join(known_faces_dir, filename)
                    img = cv2.imread(img_path)
                    if img is None:
                        logging.error(f"Failed to load image: {img_path}")
                        continue
                    faces = self.face_app.get(img)
                    if len(faces) == 0:
                        logging.warning(f"No faces detected in {img_path}")
                        continue
                    embedding = faces[0].normed_embedding
                    person_id = os.path.splitext(filename)[0]
                    authorized_personnel[person_id] = embedding
                    logging.info(f"Loaded embedding for {person_id}")
                except Exception as e:
                    logging.error(f"Error processing {img_path}: {str(e)}")
        return authorized_personnel

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.equalizeHist(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def detect_and_recognize(self, frame: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, str, str]]:
        processed_frame = self.preprocess_frame(frame)
        faces = self.face_app.get(processed_frame)
        detections = []
        for face in faces:
            embedding = face.normed_embedding
            bbox = face.bbox.astype(np.int32)
            status = "Unauthorized"
            details = "Unknown individual"
            for person_id, auth_embedding in self.authorized_personnel.items():
                similarity = np.dot(embedding, auth_embedding) / (
                    np.linalg.norm(embedding) * np.linalg.norm(auth_embedding)
                )
                if similarity > self.similarity_threshold:
                    status = "Authorized"
                    details = f"Recognized: {person_id}"
                    break
            detections.append((embedding, bbox, status, details))
        return detections

    def log_event(self, track_id: int, status: str, details: str):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new_row = pd.DataFrame([{
            "timestamp": timestamp,
            "track_id": track_id,
            "status": status,
            "details": details
        }])
        self.log_df = pd.concat([self.log_df, new_row], ignore_index=True)
        logging.info(f"Logged: {timestamp} - Track ID: {track_id} - {status} - {details}")

    def send_alert(self, track_id: int, status: str, details: str):
        if status == "Unauthorized":
            alert_message = f"Alert: Unauthorized access - Track ID: {track_id} - {details}"
            self.alert_queue.put(alert_message)
            logging.warning(alert_message)

    async def process_frame(self, frame: np.ndarray) -> bytes:
        detections = self.detect_and_recognize(frame)
        tracked_objects = self.tracker.update([(det[0], det[1]) for det in detections])
        for track_id, _, bbox in tracked_objects:
            for _, det_bbox, status, details in detections:
                if np.array_equal(bbox, det_bbox):
                    self.log_event(track_id, status, details)
                    self.send_alert(track_id, status, details)
                    x1, y1, x2, y2 = bbox
                    color = (0, 255, 0) if status == "Authorized" else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame, f"ID: {track_id} {status}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                    )
        _, buffer = cv2.imencode(".jpg", frame)
        return buffer.tobytes()

    async def video_stream(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            logging.error("Failed to open video stream")
            return
        self.running = True
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                logging.warning("Failed to read frame")
                break
            frame_bytes = await self.process_frame(frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            await asyncio.sleep(0.033)
        self.cap.release()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        logging.info("Stopped facial recognition system")

# Initialize FastAPI app
app = FastAPI(title="Facial Recognition Backend")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

facial_system = None

@app.on_event("startup")
async def startup_event():
    global facial_system
    stream_url = "rtsp://example.com/cctv_stream"
    known_faces_dir = "known_faces"
    facial_system = FacialRecognitionSystem(stream_url, known_faces_dir)

@app.on_event("shutdown")
async def shutdown_event():
    if facial_system:
        facial_system.stop()

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        facial_system.video_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.get("/logs")
async def get_logs():
    return facial_system.log_df.to_dict(orient="records")

@app.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            try:
                alert = facial_system.alert_queue.get_nowait()
                await websocket.send_text(alert)
            except queue.Empty:
                await asyncio.sleep(0.1)
    except Exception as e:
        logging.error(f"WebSocket error: {str(e)}")
    finally:
        await websocket.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)