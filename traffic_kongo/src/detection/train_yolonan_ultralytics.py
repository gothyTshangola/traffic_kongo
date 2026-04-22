from ultralytics import YOLO

def train():
    model = YOLO("configs/model_yolonan.yaml") 
    model.train(
        data="configs/data.yaml",
        imgsz=416,
        epochs=100,
        batch=32,
        device=0,
        workers=4
    )
