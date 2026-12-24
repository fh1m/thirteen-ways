import cv2
import numpy as np
import argparse
import math
import time
import sys
from collections import deque
from ultralytics import YOLO


class PIDController:
    """
    PID Controller for smooth object tracking
    """

    def __init__(
        self, kp=0.1, ki=0.01, kd=0.05, windup_guard=20.0, output_limits=(-1.0, 1.0)
    ):
        # PID coefficients
        self.kp = kp  # Proportional gain
        self.ki = ki  # Integral gain
        self.kd = kd  # Derivative gain

        # Working variables
        self.previous_error = 0
        self.integral = 0
        self.last_time = time.time()
        self.windup_guard = windup_guard
        self.output_limits = output_limits

        # Store errors for visualization
        self.errors_history = deque(maxlen=100)
        self.output_history = deque(maxlen=100)

    def compute(self, setpoint, process_variable):
        """
        Calculate PID output value based on the error between setpoint and process_variable

        Args:
            setpoint: Target value
            process_variable: Current measured value

        Returns:
            Output control value
        """
        # Calculate time difference
        current_time = time.time()
        delta_time = current_time - self.last_time

        if delta_time <= 0:
            delta_time = 0.001  # Avoid division by zero

        # Calculate error
        error = setpoint - process_variable
        self.errors_history.append(error)

        # Calculate integral term with anti-windup
        self.integral += error * delta_time
        if self.integral > self.windup_guard:
            self.integral = self.windup_guard
        elif self.integral < -self.windup_guard:
            self.integral = -self.windup_guard

        # Calculate derivative term
        derivative = 0
        if delta_time > 0:
            derivative = (error - self.previous_error) / delta_time

        # Calculate PID output
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

        # Apply output limits
        output = max(self.output_limits[0], min(output, self.output_limits[1]))

        # Store values for next iteration
        self.previous_error = error
        self.last_time = current_time
        self.output_history.append(output)

        return output

    def reset(self):
        """Reset controller state"""
        self.previous_error = 0
        self.integral = 0
        self.last_time = time.time()
        self.errors_history.clear()
        self.output_history.clear()

    def tune(self, kp=None, ki=None, kd=None):
        """Update PID parameters"""
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd

        # Reset controller state after tuning
        self.reset()


class ObjectTracker:
    """
    Object tracking using YOLOv11 with PID control for smooth tracking
    """

    def __init__(
        self,
        model_path="yolo11n.pt",
        conf_threshold=0.7,
        target_class=None,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.target_class = target_class

        # Center of image (target position)
        self.image_center_x = None
        self.image_center_y = None

        # Initialize PID controllers for x and y axes
        self.pid_x = PIDController(kp=0.1, ki=0.01, kd=0.05)
        self.pid_y = PIDController(kp=0.1, ki=0.01, kd=0.05)

        # Initialize PID controller for distance/size
        self.pid_z = PIDController(kp=0.05, ki=0.005, kd=0.02)

        # Pixel to meter conversion (calibration parameter)
        self.pixel_per_meter = 100.0

        # Store tracking history
        self.tracked_positions = deque(maxlen=60)
        self.current_track_id = None

    def setup_image_size(self, frame):
        """Set up image center coordinates"""
        h, w = frame.shape[:2]
        self.image_center_x = w // 2
        self.image_center_y = h // 2

    def detect_objects(self, frame):
        """Detect objects in frame using YOLOv11"""
        results = self.model.track(
            frame, persist=True, verbose=False, conf=self.conf_threshold
        )
        return results[0]

    def select_target(self, results):
        """Select target object from detection results"""
        # If tracking is active, find the object with same ID
        if self.current_track_id is not None and results.boxes.id is not None:
            track_ids = results.boxes.id.int().cpu().tolist()
            if self.current_track_id in track_ids:
                idx = track_ids.index(self.current_track_id)
                return results.boxes[idx]

        # Otherwise, find suitable target based on class and confidence
        if len(results.boxes) == 0:
            return None

        highest_conf_idx = 0
        highest_conf = 0

        for i, box in enumerate(results.boxes):
            # Skip if not the target class (if specified)
            if self.target_class is not None:
                cls = int(box.cls.item())
                if cls != self.target_class:
                    continue

            # Check confidence
            conf = float(box.conf.item())
            if conf > highest_conf:
                highest_conf = conf
                highest_conf_idx = i

        # Update tracked ID if we have tracking info
        selected_box = results.boxes[highest_conf_idx]
        if results.boxes.id is not None:
            self.current_track_id = int(selected_box.id.item())

        return selected_box

    def compute_control_signals(self, box):
        """Compute control signals using PID controllers"""
        if box is None:
            return None, None, None

        # Get box coordinates (center)
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = xyxy

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1
        target_size = math.sqrt(width * height)  # Target size metric

        # Store position in history
        self.tracked_positions.append((center_x, center_y))

        # Compute control signals with PID
        control_x = self.pid_x.compute(self.image_center_x, center_x)
        control_y = self.pid_y.compute(self.image_center_y, center_y)

        # Size control (optional - can be used for distance control)
        # Adjust the setpoint for the desired size
        desired_size = 200  # Example desired target size in pixels
        control_z = self.pid_z.compute(desired_size, target_size)

        return control_x, control_y, control_z

    def calculate_distance(self, box):
        """Estimate distance to object based on box size"""
        if box is None:
            return None

        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = xyxy
        width = x2 - x1
        height = y2 - y1

        # Simplified distance estimation (requires calibration for accuracy)
        distance = 1.0 / (width / self.pixel_per_meter)

        return distance

    def visualize_tracking(self, frame, box, control_x, control_y, control_z):
        """Visualize tracking and control signals on frame"""
        if box is None:
            return frame

        result = frame.copy()

        # Draw bounding box
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw box center
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        cv2.circle(result, (center_x, center_y), 5, (0, 0, 255), -1)

        # Draw line from center of image to object center
        cv2.line(
            result,
            (self.image_center_x, self.image_center_y),
            (center_x, center_y),
            (255, 0, 0),
            2,
        )

        # Draw trajectory (past positions)
        for i in range(1, len(self.tracked_positions)):
            # Get previous and current positions
            prev_pos = self.tracked_positions[i - 1]
            curr_pos = self.tracked_positions[i]

            # Draw line between positions
            cv2.line(
                result,
                (int(prev_pos[0]), int(prev_pos[1])),
                (int(curr_pos[0]), int(curr_pos[1])),
                (0, 255, 255),
                2,
            )

        # Draw control signals as colored arrows from center
        # X control (horizontal)
        arrow_length = 100
        x_end = self.image_center_x + int(control_x * arrow_length)
        cv2.arrowedLine(
            result,
            (self.image_center_x, self.image_center_y),
            (x_end, self.image_center_y),
            (255, 0, 0),
            3,
        )

        # Y control (vertical)
        y_end = self.image_center_y + int(control_y * arrow_length)
        cv2.arrowedLine(
            result,
            (self.image_center_x, self.image_center_y),
            (self.image_center_x, y_end),
            (0, 255, 0),
            3,
        )

        # Draw text with control values and distance
        distance = self.calculate_distance(box)

        cv2.putText(
            result,
            f"Control X: {control_x:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2,
        )
        cv2.putText(
            result,
            f"Control Y: {control_y:.2f}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            result,
            f"Control Z: {control_z:.2f}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

        if distance is not None:
            cv2.putText(
                result,
                f"Distance: {distance:.2f} m",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )

        # Draw target class if available
        if hasattr(box, "cls"):
            cls = int(box.cls.item())
            conf = float(box.conf.item())
            class_name = self.model.names[cls]

            label = f"{class_name} {conf:.2f}"
            cv2.putText(
                result,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        # Draw tracking ID if available
        if hasattr(box, "id") and box.id is not None:
            track_id = int(box.id.item())
            cv2.putText(
                result,
                f"ID: {track_id}",
                (x2 - 60, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

        return result

    def visualize_pid_graphs(self, frame_shape):
        """Create visualization of PID error and output history"""
        # Create graph canvas
        height, width = 200, frame_shape[1]
        graph = np.ones((height, width, 3), dtype=np.uint8) * 255

        # Draw zero line
        cv2.line(graph, (0, height // 2), (width, height // 2), (0, 0, 0), 1)

        # Draw X-axis PID history
        if len(self.pid_x.errors_history) > 1:
            # Normalize error values to fit in graph
            max_error = max(
                abs(min(self.pid_x.errors_history)),
                abs(max(self.pid_x.errors_history)),
                1.0,
            )
            scale_factor = (height // 4) / max_error

            # Draw error history
            points = []
            for i, error in enumerate(self.pid_x.errors_history):
                x = i * (width // len(self.pid_x.errors_history))
                y = height // 2 - int(error * scale_factor)
                points.append((x, y))

            for i in range(1, len(points)):
                cv2.line(graph, points[i - 1], points[i], (255, 0, 0), 2)

            # Draw output history
            points = []
            for i, output in enumerate(self.pid_x.output_history):
                x = i * (width // len(self.pid_x.output_history))
                y = height // 2 - int(output * scale_factor * 5)  # Scale for visibility
                points.append((x, y))

            for i in range(1, len(points)):
                cv2.line(graph, points[i - 1], points[i], (0, 0, 255), 2)

        # Add labels
        cv2.putText(
            graph,
            "X-axis: Error (blue), Output (red)",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
        )

        return graph

    def reset_tracking(self):
        """Reset tracking state"""
        self.tracked_positions.clear()
        self.current_track_id = None
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()


def main():
    parser = argparse.ArgumentParser(
        description="PID-based object tracking using YOLOv11"
    )
    parser.add_argument(
        "--video", type=str, default=None, help="Path to input video file"
    )
    parser.add_argument("--webcam", action="store_true", help="Use webcam as input")
    parser.add_argument(
        "--model", type=str, default="yolov11n.pt", help="YOLOv11 model path"
    )
    parser.add_argument(
        "--class-id", type=int, default=None, help="Target class ID (optional)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.3, help="Detection confidence threshold"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output video file path"
    )
    parser.add_argument("--kp", type=float, default=0.1, help="Proportional gain")
    parser.add_argument("--ki", type=float, default=0.01, help="Integral gain")
    parser.add_argument("--kd", type=float, default=0.05, help="Derivative gain")
    args = parser.parse_args()

    # Initialize object tracker
    tracker = ObjectTracker(
        model_path=args.model, conf_threshold=args.conf, target_class=args.class_id
    )

    # Set PID parameters
    tracker.pid_x.tune(kp=args.kp, ki=args.ki, kd=args.kd)
    tracker.pid_y.tune(kp=args.kp, ki=args.ki, kd=args.kd)
    tracker.pid_z.tune(
        kp=args.kp / 2, ki=args.ki / 2, kd=args.kd / 2
    )  # Less aggressive for Z

    # Determine input source
    if args.webcam:
        cap = cv2.VideoCapture(0)
    elif args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        print("Error: No input source specified. Use --video or --webcam")
        return

    if not cap.isOpened():
        print("Error: Could not open video source")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Initialize image center
    tracker.setup_image_size(np.zeros((height, width, 3), dtype=np.uint8))

    # Initialize video writer if output is specified
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height + 200))

    print("PID-based tracking started. Press 'q' to quit, 'r' to reset tracking.")
    print(f"PID parameters: Kp={args.kp}, Ki={args.ki}, Kd={args.kd}")

    # Main processing loop
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect objects
        results = tracker.detect_objects(frame)

        # Select target object
        target_box = tracker.select_target(results)

        # Compute control signals
        if target_box is not None:
            control_x, control_y, control_z = tracker.compute_control_signals(
                target_box
            )
        else:
            control_x, control_y, control_z = 0, 0, 0

        # Visualize tracking
        tracking_viz = tracker.visualize_tracking(
            frame, target_box, control_x, control_y, control_z
        )

        # Create PID graphs visualization
        pid_graph = tracker.visualize_pid_graphs(frame.shape)

        # Combine visualizations
        combined_viz = np.vstack((tracking_viz, pid_graph))

        # Display result
        cv2.imshow("PID Object Tracking", combined_viz)

        # Write to output if specified
        if writer is not None:
            writer.write(combined_viz)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            print("Tracking reset")
            tracker.reset_tracking()
        elif key == ord("+"):
            # Increase PID gains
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
            print(
                f"PID gains increased: Kp={tracker.pid_x.kp:.4f}, Ki={tracker.pid_x.ki:.4f}, Kd={tracker.pid_x.kd:.4f}"
            )
        elif key == ord("-"):
            # Decrease PID gains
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
            print(
                f"PID gains decreased: Kp={tracker.pid_x.kp:.4f}, Ki={tracker.pid_x.ki:.4f}, Kd={tracker.pid_x.kd:.4f}"
            )

    # Clean up
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
