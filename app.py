import os
import cv2
import time
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="YOLO26 ONNX Inference API", description="A lightweight, PyTorch-free computer vision API.", version="1.0.0")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],)

CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", 
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", 
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball"
]

MODEL_PATH = "models/yolo26n.onnx"
session = None
if os.path.exists(MODEL_PATH):
    print(f"Loading ONNX model from {MODEL_PATH}...")
    session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
else:
    print(f"WARNING: Model not found at {MODEL_PATH}. API will run in Mock Mode.")

def preprocess_image(image_bytes: bytes, target_size=(640, 640)):
    """Convert raw image bytes to the tensor shape expected by YOLO26."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    orig_h, orig_w = img.shape[:2]    
    img_resized = cv2.resize(img, target_size)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    input_tensor = img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    input_tensor = np.expand_dims(input_tensor, axis=0)
    return img, input_tensor, orig_w, orig_h

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Main inference endpoint."""
    start_time = time.time()    
    try:
        image_bytes = await file.read()
        orig_img, input_tensor, orig_w, orig_h = preprocess_image(image_bytes)
        detections = []
        if session:
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: input_tensor})
            predictions = outputs[0][0]
            for pred in predictions:
                if len(pred) >= 6:
                    conf = float(pred[4])
                    if conf > 0.4:
                        x1 = float(pred[0]) * (orig_w / 640)
                        y1 = float(pred[1]) * (orig_h / 640)
                        x2 = float(pred[2]) * (orig_w / 640)
                        y2 = float(pred[3]) * (orig_h / 640)
                        cls_id = int(pred[5])
                        cls_name = CLASSES[cls_id] if cls_id < len(CLASSES) else f"Class_{cls_id}"
                        detections.append({
                            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                            "confidence": round(conf, 3),
                            "class": cls_name,
                            "class_id": cls_id
                        })
        else:
            time.sleep(0.15)
            mock_w, mock_h = orig_w * 0.4, orig_h * 0.4
            cx, cy = orig_w / 2, orig_h / 2
            detections.append({
                "box": [cx - mock_w/2, cy - mock_h/2, cx + mock_w/2, cy + mock_h/2],
                "confidence": 0.985,
                "class": "mock_object",
                "class_id": 0
            })
        inference_time = round((time.time() - start_time) * 1000, 2)
        return JSONResponse(content={
            "status": "success",
            "inference_time_ms": inference_time,
            "engine": "ONNX Runtime (YOLO26 NMS-Free)",
            "detections": detections
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

@app.get("/")
def read_index():
    """Serve the frontend UI."""
    return FileResponse("index.html")