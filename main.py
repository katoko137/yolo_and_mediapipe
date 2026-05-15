import argparse
import sys

import cv2

from person_pose_overlay import PersonPoseOverlay, PersonPoseOverlayConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show YOLOv8n person boxes and MediaPipe pose landmarks from a camera."
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index.")
    parser.add_argument(
        "--pose-mode",
        choices=("roi", "full"),
        default="roi",
        help="Run MediaPipe on each YOLO person ROI or on the full frame.",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO person confidence.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = PersonPoseOverlayConfig(
        model_path=args.model,
        pose_mode=args.pose_mode,
        person_conf=args.conf,
        imgsz=args.imgsz,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Camera could not be opened: {}".format(args.camera), file=sys.stderr)
        return 1

    overlay = None
    try:
        overlay = PersonPoseOverlay(config)
        window_name = "YOLOv8n + MediaPipe Pose"

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read a frame from camera.", file=sys.stderr)
                return 1

            result = overlay.process(frame)
            cv2.imshow(window_name, result)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print("Error: {}".format(exc), file=sys.stderr)
        return 1
    finally:
        if overlay is not None:
            overlay.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
