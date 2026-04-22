import argparse
from pathlib import Path

from src.dataset import extract_frames_from_video, split_dataset
from src.detection import train, run_inference
from src.tracking import run_tracked_pipeline
from src.rules import RuleEngine
from src.pipeline import run_pipeline
from src.mobile import export_onnx, export_torchscript

def main():
    parser = argparse.ArgumentParser(description="Traffic Violation System (YOLO-Nano)")

    parser.add_argument("--mode", type=str, required=True,
                        choices=["extract", "split", "train", "infer", "track", "pipeline"],
                        help="Choose which module to run")

    parser.add_argument("--video", type=str, help="Path to input video")
    parser.add_argument("--images_dir", type=str, help="Directory containing images")
    parser.add_argument("--out_dir", type=str, help="Output directory")
    parser.add_argument("--weights", type=str, help="Path to YOLO weights")
    parser.add_argument("--rules", type=str, help="Path to rules.json")
    parser.add_argument("--step", type=int, default=10, help="Frame extraction step")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")

    args = parser.parse_args()

    if args.mode == "extract":
        if not args.video or not args.out_dir:
            raise ValueError("You must specify --video and --out_dir")
        extract_frames_from_video(Path(args.video), Path(args.out_dir), step=args.step)

    elif args.mode == "split":
        if not args.images_dir or not args.out_dir:
            raise ValueError("You must specify --images_dir and --out_dir")
        split_dataset(args.images_dir, args.out_dir)

    elif args.mode == "train":
        train_yolonan()

    elif args.mode == "infer":
        if not args.video or not args.weights:
            raise ValueError("You must specify --video and --weights")
        run_inference(args.weights, args.video, conf=args.conf)

    elif args.mode == "track":
        if not args.video or not args.weights:
            raise ValueError("You must specify --video and --weights")
        run_tracked_pipeline(args.weights, args.video)

    elif args.mode == "pipeline":
        if not args.video or not args.weights or not args.rules:
            raise ValueError("You must specify --video, --weights, and --rules")
        run_full_pipeline(args.weights, args.rules, args.video)

    else:
        raise ValueError("Unknown mode")

if __name__ == "__main__":
    main()
