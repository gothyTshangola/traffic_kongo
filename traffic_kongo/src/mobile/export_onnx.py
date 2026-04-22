from ultralytics import YOLO

def export_onnx(weights):
    model = YOLO(weights)
    model.export(format="onnx", opset=12)

if __name__ == "__main__":
    export_onnx("runs/detect/train/weights/best.pt")
