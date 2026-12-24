"""Visualization components for tracking overlays"""

import cv2
import numpy as np
from typing import Optional, Tuple
from collections import deque


class TrackingVisualizer:
    """Visualize tracking results on frames"""
    
    def __init__(self, pixel_to_meter_ratio=0.005):
        self.pixel_to_meter_ratio = pixel_to_meter_ratio
    
    def visualize_tracking(
        self,
        frame,
        box,
        control_x: Optional[float],
        control_y: Optional[float],
        control_z: Optional[float],
        image_center: Tuple[int, int],
        tracked_positions: deque,
        lost_track_counter: int,
        depth_map: Optional[np.ndarray] = None,
        depth_estimator=None,
        model=None,
        feature_similarities: Optional[deque] = None,
        feature_threshold: float = 0.7,
        fps: float = 0.0,
    ):
        """Main visualization with all overlays"""
        result = frame.copy()
        h, w = result.shape[:2]
        
        # FPS in top-right corner
        cv2.putText(
            result,
            f"FPS: {fps:.1f}",
            (w - 120, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        
        # Depth map overlay (top-left, small)
        if depth_map is not None and depth_estimator is not None:
            depth_viz = depth_estimator.visualize_depth_map(depth_map)
            depth_small = cv2.resize(depth_viz, (w // 6, h // 6))
            y_end, x_end = depth_small.shape[0], depth_small.shape[1]
            result[5 : 5 + y_end, 5 : 5 + x_end] = cv2.addWeighted(
                result[5 : 5 + y_end, 5 : 5 + x_end], 0.5, depth_small, 0.5, 0
            )
            cv2.rectangle(result, (5, 5), (5 + x_end, 5 + y_end), (255, 255, 255), 2)
            cv2.putText(
                result,
                "DEPTH",
                (10, 5 + y_end + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
            )
        
        if box is None:
            if lost_track_counter > 0:
                cv2.putText(
                    result,
                    f"LOST TRACK ({lost_track_counter})",
                    (w // 2 - 100, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
            return result
        
        # Get box info
        xyxy = box.xyxy.cpu().numpy()[0]
        x1, y1, x2, y2 = map(int, xyxy)
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        
        # Draw bounding box
        box_color = (0, 255, 0)
        if feature_similarities and len(feature_similarities) > 0:
            if feature_similarities[-1] < feature_threshold:
                box_color = (0, 165, 255)
        
        cv2.rectangle(result, (x1, y1), (x2, y2), box_color, 3)
        
        # Draw center crosshair
        cv2.drawMarker(
            result, (center_x, center_y), (0, 255, 255), cv2.MARKER_CROSS, 25, 3
        )
        
        # Line from image center to object
        cv2.line(
            result,
            image_center,
            (center_x, center_y),
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )
        
        # Image center indicator
        cv2.circle(result, image_center, 8, (0, 0, 255), -1)
        cv2.circle(result, image_center, 12, (255, 255, 255), 2)
        
        # Trajectory
        if len(tracked_positions) > 1:
            points = np.array(list(tracked_positions), dtype=np.int32)
            for i in range(1, len(points)):
                alpha = i / len(points)
                color = (int(255 * (1 - alpha)), int(150 * alpha), int(255 * alpha))
                cv2.line(
                    result,
                    tuple(points[i - 1]),
                    tuple(points[i]),
                    color,
                    2,
                    cv2.LINE_AA,
                )
        
        # Info overlay (top-right panel with semi-transparent background)
        panel_x = w - 280
        panel_y = 60
        panel_w = 270
        panel_h = 210
        overlay = result.copy()
        cv2.rectangle(
            overlay,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            (0, 0, 0),
            -1,
        )
        result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)
        
        y = panel_y + 25
        line_h = 22
        
        # Class and ID
        if model is not None:
            cls_name = model.names[int(box.cls.item())]
            conf = float(box.conf.item())
            label = f"{cls_name} {conf:.2f}"
            if box.id is not None:
                label = f"ID:{int(box.id.item())} " + label
            cv2.putText(
                result,
                label,
                (panel_x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
            )
            y += line_h
        
        # Control signals
        if control_x is not None:
            cv2.putText(
                result,
                "Control:",
                (panel_x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )
            y += line_h - 5
            cv2.putText(
                result,
                f"X: {control_x:+.3f}",
                (panel_x + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 100, 255),
                1,
            )
            y += line_h - 8
            cv2.putText(
                result,
                f"Y: {control_y:+.3f}",
                (panel_x + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 255, 100),
                1,
            )
            y += line_h - 8
            cv2.putText(
                result,
                f"Z: {control_z:+.3f}",
                (panel_x + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 100, 0),
                1,
            )
        
        return result
    
    def render_pure_cv_view(
        self,
        frame,
        pose_data: dict,
        camera_hint: str = "front",
    ):
        """Render pure CV view with overlays"""
        view = frame.copy()
        h, w = view.shape[:2]
        
        # Draw flow vectors
        good0, good1 = pose_data.get("flow_vectors", (None, None))
        if good0 is not None and good1 is not None:
            step = max(1, len(good0) // 100)
            for i in range(0, len(good0), step):
                x0, y0 = good0[i].ravel().astype(int)
                x1, y1 = good1[i].ravel().astype(int)
                cv2.arrowedLine(
                    view, (x0, y0), (x1, y1), (255, 0, 0), 1, tipLength=0.3
                )
        
        # Draw line segments
        segs = pose_data.get("line_segments", [])
        if segs:
            step = max(1, len(segs) // 100)
            for i in range(0, len(segs), step):
                x1, y1, x2, y2 = segs[i]
                cv2.line(view, (x1, y1), (x2, y2), (0, 255, 255), 1, cv2.LINE_AA)
        
        # Overlay UI
        overlay_w = 240
        overlay_h = 120
        overlay = np.zeros((overlay_h, overlay_w, 3), dtype=np.uint8)
        cv2.rectangle(overlay, (0, 0), (overlay_w - 1, overlay_h - 1), (80, 80, 80), 1)
        
        cv2.putText(
            overlay,
            f"Pure CV ({camera_hint})",
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )
        
        yaw_deg = pose_data.get("yaw_deg", 0.0)
        heading_deg = pose_data.get("heading_deg", 0.0)
        roll_deg = pose_data.get("roll_deg", 0.0)
        flow_speed = pose_data.get("flow_speed", 0.0)
        
        cv2.putText(
            overlay,
            f"Yaw d: {yaw_deg:+.2f} deg",
            (8, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 200, 255),
            1,
        )
        cv2.putText(
            overlay,
            f"Heading: {heading_deg:+.1f} deg",
            (8, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 200),
            1,
        )
        cv2.putText(
            overlay,
            f"Roll: {roll_deg:+.1f} deg",
            (8, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 255, 0),
            1,
        )
        cv2.putText(
            overlay,
            f"Flow: {flow_speed:.2f} px",
            (8, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 200, 0),
            1,
        )
        
        # Blend onto view
        y0, x0 = 10, 10
        roi = view[y0 : y0 + overlay_h, x0 : x0 + overlay_w]
        if roi.shape[:2] == overlay.shape[:2]:
            blended = cv2.addWeighted(roi, 0.6, overlay, 0.8, 0)
            view[y0 : y0 + overlay_h, x0 : x0 + overlay_w] = blended
        
        # Draw compass for heading
        import math
        cx, cy, r = w - 60, 60, 40
        cv2.circle(view, (cx, cy), r, (200, 200, 200), 1)
        heading_rad = math.radians(heading_deg)
        ex = int(cx + r * math.cos(heading_rad))
        ey = int(cy - r * math.sin(heading_rad))
        cv2.line(view, (cx, cy), (ex, ey), (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(
            view,
            "N",
            (cx - 6, cy - r - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )
        
        return view

