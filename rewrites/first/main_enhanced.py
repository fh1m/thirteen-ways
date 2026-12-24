"""
Main Orchestrator - Central System Coordinator (Enhanced v13-style UI)

This module:
- Initializes all subsystems
- Coordinates data flow between modules
- Implements main processing loop with comprehensive dashboard
- Handles configuration and CLI arguments
- Renders v13-style multi-panel visualization
"""

import argparse
import cv2
import numpy as np
import time
from typing import Optional
import sys

from dl_layer import YOLODetector, DepthEstimator, FastDINOv2FeatureExtractor
from pure_cv_stack import FrontCameraNavigation, DownCameraNavigation
from fusion_layer import SensorFusion, PIDController
from sensor_daq import CameraInterface, SensorDataAggregator, PixhawkMockInterface, DVLMockInterface
from ui_layer import Visualizer, CameraViewGrid, AlertSystem, GraphRenderer, DashboardPanel
from collections import deque


class PerceptionSystemEnhanced:
    """Enhanced perception system with v13-style dashboard"""

    def __init__(self, args):
        """Initialize enhanced perception system with full UI"""
        self.args = args
        self.running = False
        
        # Sensor aggregator
        self.sensor_daq = SensorDataAggregator()
        
        # Deep learning components
        self.yolo_detector: Optional[YOLODetector] = None
        self.depth_estimator: Optional[DepthEstimator] = None
        self.feature_extractor: Optional[FastDINOv2FeatureExtractor] = None
        
        # Pure CV components
        self.front_cv = FrontCameraNavigation()
        self.down_cv = DownCameraNavigation()
        
        # Fusion and control
        self.fusion = SensorFusion()
        self.pid_controllers = {
            "x": PIDController(kp=0.1, ki=0.01, kd=0.05),
            "y": PIDController(kp=0.1, ki=0.01, kd=0.05),
            "z": PIDController(kp=0.05, ki=0.005, kd=0.02),
        }
        
        # UI
        self.visualizer = Visualizer()
        self.alerts = self.visualizer.alerts
        self.graph_renderer = GraphRenderer()
        
        # Data history
        self.telemetry = {
            "frame_count": 0,
            "fps_history": deque(maxlen=50),
            "distance_history": deque(maxlen=200),
            "velocity_history": deque(maxlen=200),
            "heading_history": deque(maxlen=200),
            "heading_front": deque(maxlen=100),
            "heading_down": deque(maxlen=100),
            "confidence_history": deque(maxlen=200),
            "control_x": deque(maxlen=200),
            "control_y": deque(maxlen=200),
            "control_z": deque(maxlen=200),
            "error_history": {"x": deque(maxlen=200), "y": deque(maxlen=200), "z": deque(maxlen=200)},
        }
        
        # CV pose history
        self.cv_pose_history = {
            "yaw": deque(maxlen=100),
            "pitch": deque(maxlen=100),
            "roll": deque(maxlen=100),
            "heading": deque(maxlen=100),
        }
        
        # Tracking
        self.current_track_id = None
        self.target_position = None
        self.tracked_positions = deque(maxlen=60)
        self.lost_track_counter = 0
        self.max_lost_frames = 15
        
        # Frame info
        self.image_width = 640
        self.image_height = 480
        self.image_center_x = self.image_width // 2
        self.image_center_y = self.image_height // 2
        
        self.last_frame_time = time.time()

    def initialize(self) -> bool:
        """Initialize all subsystems"""
        print("=" * 60)
        print("PERCEPTION SYSTEM INITIALIZATION (ENHANCED v1.0)")
        print("=" * 60)
        
        # Initialize cameras
        print("\n[1] Initializing cameras...")
        try:
            source1 = self.args.source if not self.args.source.isdigit() else int(self.args.source)
            self.sensor_daq.add_camera("front", source1, "front")
            print(f"✓ Front camera initialized: {source1}")
        except Exception as e:
            print(f"✗ Failed to initialize front camera: {e}")
            return False
        
        if self.args.source2:
            try:
                source2 = self.args.source2 if not self.args.source2.isdigit() else int(self.args.source2)
                self.sensor_daq.add_camera("down", source2, "down")
                print(f"✓ Down camera initialized: {source2}")
            except Exception as e:
                print(f"⚠ Failed to initialize down camera: {e}")
        
        # Initialize YOLO
        print("\n[2] Initializing YOLO detection...")
        try:
            model_path = self.args.model_front or self.args.model
            self.yolo_detector = YOLODetector(model_path, self.args.conf)
            print(f"✓ YOLO loaded: {model_path}")
        except Exception as e:
            print(f"✗ Failed to load YOLO: {e}")
            return False
        
        # Initialize depth estimation
        if not self.args.no_depth:
            print("\n[3] Initializing depth estimation...")
            try:
                self.depth_estimator = DepthEstimator(self.args.depth_model)
                print(f"✓ Depth estimator loaded: {self.args.depth_model}")
            except Exception as e:
                print(f"⚠ Failed to load depth estimator: {e}")
        
        # Initialize DINOv2
        if not self.args.no_dinov2:
            print("\n[4] Initializing DINOv2 features...")
            try:
                self.feature_extractor = FastDINOv2FeatureExtractor()
                print("✓ DINOv2 loaded")
            except Exception as e:
                print(f"⚠ Failed to load DINOv2: {e}")
        
        # Initialize Pixhawk (mock for now)
        print("\n[5] Initializing Pixhawk...")
        try:
            pixhawk = PixhawkMockInterface()
            pixhawk.connect("MOCK")
            self.sensor_daq.set_pixhawk(pixhawk)
            print("✓ Pixhawk (mock) initialized")
        except Exception as e:
            print(f"⚠ Pixhawk initialization failed: {e}")
        
        # Initialize DVL (mock for now)
        print("\n[6] Initializing DVL...")
        try:
            dvl = DVLMockInterface()
            dvl.connect("MOCK")
            self.sensor_daq.set_dvl(dvl)
            print("✓ DVL (mock) initialized")
        except Exception as e:
            print(f"⚠ DVL initialization failed: {e}")
        
        print("\n" + "=" * 60)
        print("INITIALIZATION COMPLETE - Ready for operation")
        print("=" * 60)
        self.running = True
        return True

    def process_frame(self, frames: dict) -> bool:
        """Process one frame from all cameras"""
        if "front" not in frames:
            return False
        
        front_frame = frames["front"]
        down_frame = frames.get("down")
        
        self.telemetry["frame_count"] += 1
        
        # Setup image dimensions
        h, w = front_frame.shape[:2]
        if self.image_width != w or self.image_height != h:
            self.image_width = w
            self.image_height = h
            self.image_center_x = w // 2
            self.image_center_y = h // 2
        
        # Detect objects (front camera)
        try:
            results = self.yolo_detector.detect(front_frame, self.args.imgsz)
            if len(results.boxes) > 0:
                # Select best detection
                box = results.boxes[0]
                self.current_track_id = int(box.id.item()) if box.id is not None else None
                
                xyxy = box.xyxy.cpu().numpy()[0]
                cx = (xyxy[0] + xyxy[2]) / 2
                cy = (xyxy[1] + xyxy[3]) / 2
                self.target_position = (cx, cy)
                self.tracked_positions.append(self.target_position)
                self.lost_track_counter = 0
                
                # Compute control signals (simple proportional for now)
                error_x = cx - self.image_center_x
                error_y = cy - self.image_center_y
                
                control_x = self.pid_controllers["x"].compute(error_x)
                control_y = self.pid_controllers["y"].compute(error_y)
                control_z = self.pid_controllers["z"].compute(0)  # No vertical control for now
                
                self.telemetry["control_x"].append(control_x)
                self.telemetry["control_y"].append(control_y)
                self.telemetry["control_z"].append(control_z)
                
                # Depth estimation
                if self.depth_estimator:
                    try:
                        depth_map = self.depth_estimator.estimate_depth(front_frame)
                        mean_d, med_d, min_d = self.depth_estimator.get_object_depth(depth_map, xyxy)
                        if med_d is not None:
                            self.telemetry["distance_history"].append(med_d)
                    except:
                        pass
            else:
                self.lost_track_counter += 1
        except Exception as e:
            print(f"⚠ Detection error: {e}")
            return False
        
        # Pure CV processing
        try:
            front_cv_result = self.front_cv.process_frame(front_frame)
            if front_cv_result and "heading_deg" in front_cv_result:
                self.telemetry["heading_front"].append(front_cv_result["heading_deg"])
                self.cv_pose_history["yaw"].append(front_cv_result.get("yaw_deg", 0))
                self.cv_pose_history["roll"].append(front_cv_result.get("roll_deg", 0))
            
            if down_frame is not None:
                down_cv_result = self.down_cv.process_frame(down_frame)
                if down_cv_result and "heading_deg" in down_cv_result:
                    self.telemetry["heading_down"].append(down_cv_result["heading_deg"])
        except Exception as e:
            print(f"⚠ Pure CV error: {e}")
        
        # Sensor fusion
        try:
            front_heading = self.telemetry["heading_front"][-1] if self.telemetry["heading_front"] else None
            down_heading = self.telemetry["heading_down"][-1] if self.telemetry["heading_down"] else None
            
            fused_heading, fused_conf = self.fusion.fuse_heading(
                front_heading=front_heading,
                front_confidence=0.8 if front_heading else 0.0,
                down_heading=down_heading,
                down_confidence=0.7 if down_heading else 0.0,
            )
            
            if fused_heading is not None:
                self.telemetry["heading_history"].append(fused_heading)
                self.telemetry["confidence_history"].append(fused_conf)
        except Exception as e:
            print(f"⚠ Fusion error: {e}")
        
        # Update FPS
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_frame_time + 1e-6)
        self.telemetry["fps_history"].append(fps)
        self.last_frame_time = current_time
        
        return True

    def create_side_panel(self, height: int, camera_name: str = "CAM") -> np.ndarray:
        """Create large side panel with PID and CV graphs (v13-style)"""
        panel_width = 280
        panel = np.ones((height, panel_width, 3), dtype=np.uint8) * 20
        
        y = 15
        
        # Title
        cv2.putText(
            panel,
            f"{camera_name} - PID & PURE CV",
            (10, y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )
        y += 35
        
        # Control graphs
        graph_h = 80
        graph_w = panel_width - 20
        
        g_x = self.graph_renderer.draw_mini_graph(
            graph_w, graph_h, self.telemetry["control_x"], (0, 100, 255), "Ctrl X", (-1.2, 1.2)
        )
        panel[y : y + graph_h, 10 : 10 + graph_w] = g_x
        y += graph_h + 8
        
        g_y = self.graph_renderer.draw_mini_graph(
            graph_w, graph_h, self.telemetry["control_y"], (0, 255, 100), "Ctrl Y", (-1.2, 1.2)
        )
        panel[y : y + graph_h, 10 : 10 + graph_w] = g_y
        y += graph_h + 8
        
        g_z = self.graph_renderer.draw_mini_graph(
            graph_w, graph_h, self.telemetry["control_z"], (255, 100, 0), "Ctrl Z", (-1.2, 1.2)
        )
        panel[y : y + graph_h, 10 : 10 + graph_w] = g_z
        y += graph_h + 8
        
        # Pure CV graphs
        g_yaw = self.graph_renderer.draw_mini_graph(
            graph_w, 70, self.cv_pose_history["yaw"], (0, 200, 255), "Yaw (deg)", None
        )
        if y + 70 < height:
            panel[y : y + 70, 10 : 10 + graph_w] = g_yaw
            y += 70 + 8
        
        g_heading = self.graph_renderer.draw_mini_graph(
            graph_w, 70, self.cv_pose_history["heading"], (0, 255, 200), "Heading (deg)", None
        )
        if y + 70 < height:
            panel[y : y + 70, 10 : 10 + graph_w] = g_heading
        
        return panel

    def create_telemetry_panel(self, width: int) -> np.ndarray:
        """Create telemetry panel with stats"""
        panel = np.ones((80, width, 3), dtype=np.uint8) * 30
        
        cv2.putText(
            panel,
            "TELEMETRY",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )
        
        x = 15
        line_h = 25
        
        # FPS
        if self.telemetry["fps_history"]:
            avg_fps = np.mean(list(self.telemetry["fps_history"]))
            cv2.putText(
                panel,
                f"FPS: {avg_fps:.1f}",
                (x, line_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
            )
            x += 120
        
        # Distance
        if self.telemetry["distance_history"]:
            dist = self.telemetry["distance_history"][-1]
            cv2.putText(
                panel,
                f"Distance: {dist:.2f}m",
                (x, line_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (100, 200, 255),
                1,
            )
            x += 150
        
        # Heading
        if self.telemetry["heading_history"]:
            heading = self.telemetry["heading_history"][-1]
            cv2.putText(
                panel,
                f"Heading: {heading:+.1f}°",
                (x, line_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 200),
                1,
            )
            x += 140
        
        # Tracking
        status_color = (0, 255, 0) if self.lost_track_counter == 0 else (0, 0, 255)
        status_text = "TRACKING" if self.lost_track_counter == 0 else f"LOST({self.lost_track_counter})"
        cv2.putText(
            panel,
            f"Status: {status_text}",
            (x, line_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            status_color,
            2,
        )
        
        return panel

    def create_fusion_panel(self, width: int) -> np.ndarray:
        """Create fusion and control panel"""
        panel = np.ones((100, width, 3), dtype=np.uint8) * 28
        
        cv2.putText(
            panel,
            "FUSION (Front + Down)",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )
        
        # Front heading
        x, y = 15, 45
        if self.telemetry["heading_front"]:
            h_front = self.telemetry["heading_front"][-1]
            cv2.putText(
                panel,
                f"Front: {h_front:+.1f}°",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 200, 255),
                1,
            )
        
        # Down heading
        if self.telemetry["heading_down"]:
            h_down = self.telemetry["heading_down"][-1]
            cv2.putText(
                panel,
                f"Down: {h_down:+.1f}°",
                (x + 200, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 150),
                1,
            )
        
        # Fused
        if self.telemetry["heading_history"]:
            h_fused = self.telemetry["heading_history"][-1]
            conf = self.telemetry["confidence_history"][-1] if self.telemetry["confidence_history"] else 0.0
            cv2.putText(
                panel,
                f"Fused: {h_fused:+.1f}° (conf={conf:.2f})",
                (x + 400, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 200),
                1,
            )
        
        # Control commands
        y = 70
        if self.telemetry["control_x"]:
            cx = self.telemetry["control_x"][-1]
            cy = self.telemetry["control_y"][-1]
            cz = self.telemetry["control_z"][-1]
            cv2.putText(
                panel,
                f"Ctrl: X={cx:+.3f} Y={cy:+.3f} Z={cz:+.3f}",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (100, 200, 255),
                1,
            )
        
        return panel

    def render_output(self, frames: dict) -> np.ndarray:
        """Render complete v13-style dashboard"""
        grid_h = 480
        
        # Main video grid (1x2 or 2x2)
        if "down" in frames and frames["down"] is not None:
            # 2x2 grid
            front_display = cv2.resize(frames["front"], (640, 240))
            down_display = cv2.resize(frames["down"], (640, 240))
            
            front_display = self.visualizer.render_tracking_overlay(
                front_display,
                confidence=0.8 if self.lost_track_counter == 0 else 0.0
            )
            
            row1 = np.hstack([front_display, cv2.cvtColor(cv2.Canny(frames["front"], 100, 200), cv2.COLOR_GRAY2BGR)])
            row2 = np.hstack([down_display, cv2.cvtColor(cv2.Canny(frames["down"], 100, 200), cv2.COLOR_GRAY2BGR)])
            main_grid = np.vstack([row1, row2])
            main_grid = cv2.resize(main_grid, (1280, grid_h))
        else:
            # 1x2 grid
            front_display = cv2.resize(frames["front"], (640, grid_h))
            front_display = self.visualizer.render_tracking_overlay(
                front_display,
                confidence=0.8 if self.lost_track_counter == 0 else 0.0
            )
            
            # Add depth overlay if available
            depth_display = cv2.cvtColor(cv2.Canny(frames["front"], 100, 200), cv2.COLOR_GRAY2BGR)
            depth_display = cv2.resize(depth_display, (640, grid_h))
            
            main_grid = np.hstack([front_display, depth_display])
        
        # Side panels
        side_h = grid_h
        left_panel = self.create_side_panel(side_h, "Front")
        right_panel = self.create_side_panel(side_h, "Front")
        
        # Combine main grid with side panels
        grid_with_sides = np.hstack([left_panel, main_grid, right_panel])
        
        # Bottom panels
        telemetry_panel = self.create_telemetry_panel(grid_with_sides.shape[1])
        fusion_panel = self.create_fusion_panel(grid_with_sides.shape[1])
        
        # Final composite
        output = np.vstack([grid_with_sides, telemetry_panel, fusion_panel])
        
        return output

    def run(self):
        """Main perception system loop"""
        print("\n" + "=" * 60)
        print("PERCEPTION SYSTEM RUNNING (Enhanced UI)")
        print("=" * 60)
        print("Controls:")
        print("  q = Quit")
        print("  r = Reset tracking")
        print("  + = Increase PID gains")
        print("  - = Decrease PID gains")
        print("=" * 60 + "\n")
        
        while self.running:
            # Get sensor data
            sensor_data = self.sensor_daq.get_sensor_data()
            frames = sensor_data.get("cameras", {})
            
            if not frames:
                time.sleep(0.01)
                continue
            
            # Process frame
            if not self.process_frame(frames):
                time.sleep(0.01)
                continue
            
            # Render output
            try:
                output = self.render_output(frames)
                cv2.imshow("Perception System v1.0 - Enhanced Dashboard", output)
            except Exception as e:
                print(f"⚠ Render error: {e}")
            
            # Handle input
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                self.running = False
            elif key == ord("r"):
                self.reset_tracking()
                print("✓ Tracking reset")
            elif key == ord("+"):
                for pid in self.pid_controllers.values():
                    pid.tune(kp=pid.kp * 1.1, ki=pid.ki * 1.1, kd=pid.kd * 1.1)
                print(f"PID↑ Kp={self.pid_controllers['x'].kp:.4f}")
            elif key == ord("-"):
                for pid in self.pid_controllers.values():
                    pid.tune(kp=pid.kp * 0.9, ki=pid.ki * 0.9, kd=pid.kd * 0.9)
                print(f"PID↓ Kp={self.pid_controllers['x'].kp:.4f}")

    def reset_tracking(self):
        """Reset tracking state"""
        self.current_track_id = None
        self.target_position = None
        self.tracked_positions.clear()
        self.lost_track_counter = 0
        for pid in self.pid_controllers.values():
            pid.reset()

    def cleanup(self):
        """Clean up resources"""
        print("\n" + "=" * 60)
        print("SHUTTING DOWN")
        print("=" * 60)
        
        self.sensor_daq.cleanup()
        cv2.destroyAllWindows()
        
        # Print statistics
        print("\nFinal Statistics:")
        print(f"Frames processed: {self.telemetry['frame_count']}")
        if self.telemetry["fps_history"]:
            print(f"Average FPS: {np.mean(list(self.telemetry['fps_history'])):.2f}")
        if self.telemetry["distance_history"]:
            print(f"Average distance: {np.mean(list(self.telemetry['distance_history'])):.2f}m")
        if self.telemetry["heading_history"]:
            print(f"Final heading: {self.telemetry['heading_history'][-1]:.1f}°")
        if self.telemetry["control_x"]:
            avg_ctrl_x = np.mean(list(self.telemetry["control_x"]))
            print(f"Average control X: {avg_ctrl_x:+.3f}")
        print("=" * 60)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Perception System v1.0 - Enhanced Visual Navigation"
    )
    parser.add_argument(
        "--source", type=str, default="0", help="Front camera source (0=webcam, or path)"
    )
    parser.add_argument(
        "--source2", type=str, default=None, help="Down camera source (optional)"
    )
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO model")
    parser.add_argument(
        "--model-front", type=str, default=None, help="YOLO model for front camera"
    )
    parser.add_argument(
        "--model-down", type=str, default=None, help="YOLO model for down camera"
    )
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    parser.add_argument(
        "--depth-model", type=str, default="midas", choices=["midas", "zoedepth"]
    )
    parser.add_argument("--no-dinov2", action="store_true", help="Disable DINOv2")
    parser.add_argument("--no-depth", action="store_true", help="Disable depth estimation")
    parser.add_argument(
        "--target-class", type=int, default=None, help="Target class ID"
    )
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    
    args = parser.parse_args()
    
    # Create and run system
    system = PerceptionSystemEnhanced(args)
    
    try:
        if not system.initialize():
            print("✗ Initialization failed")
            return 1
        
        system.run()
    except KeyboardInterrupt:
        print("\n✓ Interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        system.cleanup()
        return 0


if __name__ == "__main__":
    sys.exit(main())
