import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

class TrackerWrapper:
    def __init__(self):
        self.tracker = DeepSort(max_age=30)

    def update(self, detections):
        ds_inp = []
        for x1, y1, x2, y2, conf, cls in detections:
            ds_inp.append(([x1, y1, x2 - x1, y2 - y1], conf, cls))
        tracks = self.tracker.update_tracks(ds_inp, frame=None)
        out = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, w, h = t.to_ltrb()
            out.append({
                "track_id": t.track_id,
                "bbox": [x1, y1, x1 + w, y1 + h],
                "class_id": t.get_det_class(),
                "conf": t.get_det_conf()
            })
        return out
