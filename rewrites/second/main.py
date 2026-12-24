"""Main entry point for perception system"""

import cv2
import argparse
import numpy as np
from pipeline.tracker_pipeline import TrackerPipeline
from ui.dashboard import Dashboard


def main():
    parser = argparse.ArgumentParser(
        description="Advanced Tracker with Comprehensive Visualization"
    )
    parser.add_argument(
        "--source", type=str, default="0", help="Video source (0=webcam)"
    )
    parser.add_argument(
        "--source2", type=str, default=None, help="Second video source (optional)"
    )
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO model")
    parser.add_argument(
        "--model-front", type=str, default=None, help="YOLO model path for front camera"
    )
    parser.add_argument(
        "--model-down", type=str, default=None, help="YOLO model path for down camera"
    )
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument(
        "--imgsz", type=int, default=640, help="YOLO inference image size"
    )
    parser.add_argument(
        "--depth-model", type=str, default="midas", choices=["midas", "zoedepth"]
    )
    parser.add_argument("--no-dinov2", action="store_true", help="Disable DINOv2")
    parser.add_argument(
        "--no-depth", action="store_true", help="Disable depth estimation"
    )
    parser.add_argument(
        "--target-class", type=int, default=None, help="Target class ID"
    )
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    
    args = parser.parse_args()
    
    print("Initializing Advanced Object Tracker...")
    
    # Initialize tracker for first camera
    tracker = TrackerPipeline(
        model_path=(args.model_front if args.model_front else args.model),
        conf_threshold=args.conf,
        use_dinov2=not args.no_dinov2,
        use_depth=not args.no_depth,
        depth_model=args.depth_model,
        target_class=args.target_class,
        role="front",
        imgsz=args.imgsz,
    )
    
    # Open video sources
    source = args.source if not args.source.isdigit() else int(args.source)
    cap = cv2.VideoCapture(source)
    
    # Optional second source
    cap2 = None
    tracker2 = None
    
    if args.source2:
        src2 = args.source2 if not args.source2.isdigit() else int(args.source2)
        cap2 = cv2.VideoCapture(src2)
        if not cap2.isOpened():
            print(
                f"Warning: Could not open second source {args.source2}. Running single stream."
            )
            cap2 = None
        else:
            tracker2 = TrackerPipeline(
                model_path=(
                    args.model_down
                    if args.model_down
                    else (args.model_front if args.model_front else args.model)
                ),
                conf_threshold=args.conf,
                use_dinov2=not args.no_dinov2,
                use_depth=not args.no_depth,
                depth_model=args.depth_model,
                target_class=args.target_class,
                role="down",
                imgsz=args.imgsz,
            )
    
    if not cap.isOpened():
        print(f"Error: Could not open {source}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if cap2:
        fps2 = int(cap2.get(cv2.CAP_PROP_FPS)) or fps
        width2 = int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
        height2 = int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Source1: {source} | {width}x{height} @ {fps}FPS")
        print(f"Source2: {args.source2} | {width2}x{height2} @ {fps2}FPS")
    else:
        print(f"Source: {source} | Resolution: {width}x{height} @ {fps}FPS")
    
    print("\nControls:")
    print("  'q' - Quit")
    print("  'r' - Reset tracking")
    print("  '+'/'-' - Adjust PID gains")
    print("\nStarting...\n")
    
    # Initialize dashboard
    dashboard = Dashboard()
    
    # Video writer
    writer = None
    if args.output:
        sidebar_w = 320 * 2  # left + right
        if cap2:
            output_width = width * 2 + sidebar_w
            output_height = height * 2 + 220 + 140  # grid + bottom + fusion
        else:
            output_width = width * 2 + sidebar_w
            output_height = height + 220 + 140
        
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            args.output, fourcc, fps, (output_width, output_height)
        )
        print(f"Recording to: {args.output}")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process first camera
            result1 = tracker.process_frame(frame)
            dl_view_1, cv_view_1 = tracker.visualize_frame(frame, result1)
            tracker1_data = tracker.get_panel_data()
            
            # Process second camera if available
            dl_view_2 = None
            cv_view_2 = None
            tracker2_data = None
            
            if cap2 and tracker2:
                ret2, frame2 = cap2.read()
                if not ret2:
                    cap2.release()
                    cap2 = None
                else:
                    result2 = tracker2.process_frame(frame2)
                    dl_view_2, cv_view_2 = tracker2.visualize_frame(frame2, result2)
                    tracker2_data = tracker2.get_panel_data()
            
            # Create dashboard
            final_output = dashboard.create_dashboard(
                dl_view_1,
                cv_view_1,
                tracker1_data,
                dl_view_2,
                cv_view_2,
                tracker2_data,
            )
            
            # Display
            window_title = (
                "Visual Nav - DL & PureCV (Dual)"
                if cap2 and tracker2
                else "Visual Nav - DL & PureCV"
            )
            cv2.imshow(window_title, final_output)
            
            if writer is not None:
                writer.write(final_output)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                tracker.reset_tracking()
                if tracker2:
                    tracker2.reset_tracking()
            elif key == ord("+"):
                tracker.pid_x.tune(
                    kp=tracker.pid_x.kp * 1.1,
                    ki=tracker.pid_x.ki * 1.1,
                    kd=tracker.pid_x.kd * 1.1,
                )
                tracker.pid_y.tune(
                    kp=tracker.pid_y.kp * 1.1,
                    ki=tracker.pid_y.ki * 1.1,
                    kd=tracker.pid_y.kd * 1.1,
                )
                print(f"PID↑: Kp={tracker.pid_x.kp:.4f}")
                if tracker2:
                    tracker2.pid_x.tune(
                        kp=tracker2.pid_x.kp * 1.1,
                        ki=tracker2.pid_x.ki * 1.1,
                        kd=tracker2.pid_x.kd * 1.1,
                    )
                    tracker2.pid_y.tune(
                        kp=tracker2.pid_y.kp * 1.1,
                        ki=tracker2.pid_y.ki * 1.1,
                        kd=tracker2.pid_y.kd * 1.1,
                    )
            elif key == ord("-"):
                tracker.pid_x.tune(
                    kp=tracker.pid_x.kp * 0.9,
                    ki=tracker.pid_x.ki * 0.9,
                    kd=tracker.pid_x.kd * 0.9,
                )
                tracker.pid_y.tune(
                    kp=tracker.pid_y.kp * 0.9,
                    ki=tracker.pid_y.ki * 0.9,
                    kd=tracker.pid_y.kd * 0.9,
                )
                print(f"PID↓: Kp={tracker.pid_x.kp:.4f}")
                if tracker2:
                    tracker2.pid_x.tune(
                        kp=tracker2.pid_x.kp * 0.9,
                        ki=tracker2.pid_x.ki * 0.9,
                        kd=tracker2.pid_x.kd * 0.9,
                    )
                    tracker2.pid_y.tune(
                        kp=tracker2.pid_y.kp * 0.9,
                        ki=tracker2.pid_y.ki * 0.9,
                        kd=tracker2.pid_y.kd * 0.9,
                    )
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        cap.release()
        if cap2:
            cap2.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        print("\n=== Statistics ===")
        print(f"Frames: {tracker.frame_count}")
        if tracker.fps_history:
            print(f"Avg FPS: {np.mean(list(tracker.fps_history)):.2f}")
        if tracker.distance_history:
            print(f"Avg Distance: {np.mean(list(tracker.distance_history)):.2f}m")
        
        if tracker2:
            print("=== Stream 2 ===")
            print(f"Frames: {tracker2.frame_count}")
            if tracker2.fps_history:
                print(f"Avg FPS: {np.mean(list(tracker2.fps_history)):.2f}")
            if tracker2.distance_history:
                print(f"Avg Distance: {np.mean(list(tracker2.distance_history)):.2f}m")
        
        print("==================")


if __name__ == "__main__":
    main()

