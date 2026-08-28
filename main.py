import base64
import io
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from PIL import Image
from ultralytics import YOLO

app = FastAPI(title="Cavity Detector API")

# --- CẤU HÌNH CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- LOAD MODEL YOLO ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(BASE_DIR / "best.pt")

# Khởi tạo model 1 lần khi khởi động app
model = YOLO(MODEL_PATH)

# --- KHAI BÁO SCHEMA DỮ LIỆU ---
class DetectRequest(BaseModel):
    image: str  # Dữ liệu data URL dạng "data:image/jpeg;base64,...."

class Detection(BaseModel):
    label: str
    confidence: float
    bbox: list[float]  # [x, y, w, h]

class DetectResponse(BaseModel):
    detections: list[Detection]

# --- HÀM XỬ LÝ ẢNH VÀ DỰ ĐOÁN ---
def decode_base64_image(data_url: str) -> Image.Image:
    """Chuyển data URL base64 từ frontend thành ảnh PIL RGB"""
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    image_bytes = base64.b64decode(data_url)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")

def detect_cavities(image: Image.Image) -> list[Detection]:
    """Chạy model YOLO trên ảnh và gom kết quả"""
    results = model.predict(image, conf=0.1, verbose=False)[0]
    detections = []
    
    if results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                Detection(
                    label=model.names[int(box.cls[0])],
                    confidence=round(float(box.conf[0]), 3),
                    bbox=[round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                )
            )
    return detections

# --- CÁC ROUTE / ENDPOINT ---

# 1. API phân tích nhận diện
@app.post("/api/detect", response_model=DetectResponse)
def detect(req: DetectRequest):
    image = decode_base64_image(req.image)
    detections = detect_cavities(image)
    return DetectResponse(detections=detections)

# 2. API kiểm tra server
@app.get("/api/health")
def health_check():
    return {"status": "ok", "message": "Backend đang hoạt động tốt!"}

# 3. Trả về giao diện index.html khi vào trang chủ
@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    html_path = BASE_DIR / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path), media_type="text/html")
    return HTMLResponse(
        content="<h2>Lỗi: Không tìm thấy file index.html ở thư mục gốc!</h2>",
        status_code=404
    )
