from ultralytics import YOLO

def export_torchscript(weights):
    model = YOLO(weights)
    model.export(format="torchscript")

if __name__ == "__main__":
    export_torchscript("runs/detect/train/weights/best.pt")
