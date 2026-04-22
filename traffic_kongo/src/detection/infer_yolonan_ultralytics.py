from ultralytics import YOLO
import cv2

def run_inference(weights, video_path, out_path=None, conf=0.4):
    model = YOLO(weights)
    cap = cv2.VideoCapture(video_path)
    writer = None
    if out_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame, conf=conf)[0]
        annotated = results.plot()
        if writer:
            writer.write(annotated)
        cv2.imshow("detections", annotated)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

