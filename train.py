import os
from ultralytics import YOLO

def main():
    """
    This script handles the training and exporting with an output onnx file needed for the prod container.
    """
    print("Initialising YOLO26 nano...")
    model = YOLO("yolo26n.pt")
    print("Finetuning model with default coco dataset")
    model.train(data='coco128.yaml', epochs=3, imgsz=640)
    os.makedirs('models', exist_ok=True)
    print("Exporting to ONNX format...")
    model.export(format="onnx", imgsz=640)
    export_path = model.export(format="onnx", imgsz=640)
    if os.path.exists(export_path):
        target_path = os.path.join('models', 'yolo26n.onnx')
        os.rename(export_path, target_path)
        print(f"Model exported to {target_path}")
    else:
        print("Export failed")

if __name__ == "__main__":
    main()