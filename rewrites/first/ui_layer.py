"""
UI Layer - Visualization and Dashboard

This module provides:
- Multi-camera video display with PID overlays
- Real-time graphs and plots (control, fusion, telemetry)
- Sensor status indicators
- Navigation state visualization
- Alert system
- Comprehensive multi-panel dashboard (matching v13)
"""

import cv2
import numpy as np
import math
from typing import Optional, List, Tuple, Dict
from collections import deque


class GraphRenderer:
    """Render mini graphs and plots"""

    @staticmethod
    def draw_mini_graph(
        width: int,
        height: int,
        data: deque,
        color: Tuple[int, int, int],
        title: str = "",
        y_range: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        """
        Draw a mini line graph.
        
        Args:
            width: Graph width in pixels
            height: Graph height in pixels
            data: Deque of data points
            color: BGR color tuple
            title: Graph title
            y_range: (y_min, y_max) or None for auto
            
        Returns:
            Graph image (BGR)
        """
        graph = np.ones((height, width, 3), dtype=np.uint8) * 30

        if len(data) < 2:
            cv2.putText(
                graph, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1
            )
            return graph

        # Title
        cv2.putText(
            graph, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1
        )

        # Border
        margin = 5
        cv2.rectangle(
            graph, (margin, 20), (width - margin, height - margin), (80, 80, 80), 1
        )

        # Plot area
        plot_height = height - 25 - margin
        plot_width = width - 2 * margin
        data_list = list(data)
        
        # Filter out None values
        data_list_clean = [x for x in data_list if x is not None]
        if not data_list_clean:
            data_list_clean = [0.0]  # Default to zero if all None

        if y_range is None:
            y_min, y_max = min(data_list_clean), max(data_list_clean)
            y_range_val = max(abs(y_min), abs(y_max), 0.1)
            y_min, y_max = -y_range_val, y_range_val
        else:
            y_min, y_max = y_range

        # Zero line
        if y_min < 0 < y_max:
            zero_y = 20 + int((1 - (0 - y_min) / (y_max - y_min)) * plot_height)
            cv2.line(graph, (margin, zero_y), (width - margin, zero_y), (60, 60, 60), 1)

        # Plot data
        points = []
        for i, value in enumerate(data_list):
            if value is None:
                value = 0.0  # Replace None with 0
            x = margin + int((i / max(len(data_list) - 1, 1)) * plot_width)
            normalized = (value - y_min) / (y_max - y_min + 1e-8)
            normalized = max(0, min(1, normalized))
            y = 20 + int((1 - normalized) * plot_height)
            points.append((x, y))

        for i in range(1, len(points)):
            cv2.line(graph, points[i - 1], points[i], color, 1, cv2.LINE_AA)

        # Current value
        if len(data_list) > 0:
            curr_val = data_list[-1]
            if curr_val is None:
                curr_val = 0.0
            cv2.putText(
                graph,
                f"{curr_val:+.2f}",
                (width - 55, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
            )

        return graph

    @staticmethod
    def draw_stacked_multi_line_graph(
        width: int,
        height: int,
        data_dict: Dict[str, deque],
        colors: Dict[str, Tuple[int, int, int]],
        title: str = "",
        y_range: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        """
        Draw graph with multiple overlaid lines.
        
        Args:
            width: Graph width
            height: Graph height
            data_dict: {"line_name": deque(...), ...}
            colors: {"line_name": (b, g, r), ...}
            title: Graph title
            y_range: Y-axis range
            
        Returns:
            Graph image
        """
        panel = np.ones((height, width, 3), dtype=np.uint8) * 30

        cv2.putText(
            panel, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
        )

        margin_left = 40
        margin_right = 20
        margin_top = 30
        margin_bottom = 20

        plot_width = width - margin_left - margin_right
        plot_height = height - margin_top - margin_bottom

        # Axes
        cv2.line(
            panel,
            (margin_left, margin_top),
            (margin_left, height - margin_bottom),
            (150, 150, 150),
            2,
        )
        cv2.line(
            panel,
            (margin_left, height - margin_bottom),
            (width - margin_right, height - margin_bottom),
            (150, 150, 150),
            2,
        )

        # Determine y_range
        if y_range is None:
            all_vals = []
            for data in data_dict.values():
                all_vals.extend(list(data))
            if all_vals:
                y_min, y_max = min(all_vals), max(all_vals)
                y_range_val = max(abs(y_min), abs(y_max), 0.1)
                y_min, y_max = -y_range_val, y_range_val
            else:
                y_min, y_max = -1, 1
        else:
            y_min, y_max = y_range

        # Zero line
        if y_min < 0 < y_max:
            zero_y = margin_top + int((1 - (0 - y_min) / (y_max - y_min)) * plot_height)
            cv2.line(
                panel,
                (margin_left, zero_y),
                (width - margin_right, zero_y),
                (80, 80, 80),
                1,
            )

        # Plot each line
        for line_name, data in data_dict.items():
            if len(data) < 2:
                continue
            color = colors.get(line_name, (100, 100, 255))
            data_list = list(data)
            points = []
            for i, value in enumerate(data_list):
                x = margin_left + int((i / max(len(data_list) - 1, 1)) * plot_width)
                normalized = (value - y_min) / (y_max - y_min + 1e-8)
                normalized = max(0, min(1, normalized))
                y = margin_top + int((1 - normalized) * plot_height)
                points.append((x, y))

            for i in range(1, len(points)):
                cv2.line(panel, points[i - 1], points[i], color, 2, cv2.LINE_AA)

        return panel


class DashboardPanel:
    """Dashboard panel with organized information"""

    def __init__(self, width: int, height: int):
        """
        Initialize dashboard.
        
        Args:
            width: Panel width
            height: Panel height
        """
        self.width = width
        self.height = height
        self.panel = np.ones((height, width, 3), dtype=np.uint8) * 25

    def add_title(self, title: str, x: int = 10, y: int = 25):
        """Add panel title."""
        cv2.putText(
            self.panel,
            title,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    def add_text(
        self, text: str, x: int = 15, y: int = 50, color: Tuple[int, int, int] = (200, 200, 200)
    ):
        """Add text to panel."""
        cv2.putText(
            self.panel,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
        )

    def add_separator(self, y: int, color: Tuple[int, int, int] = (80, 80, 80)):
        """Add horizontal separator."""
        cv2.line(self.panel, (10, y), (self.width - 10, y), color, 1)

    def get_panel(self) -> np.ndarray:
        """Get rendered panel."""
        return self.panel.copy()


class SensorStatusPanel(DashboardPanel):
    """Sensor status and health indicators"""

    def __init__(self, width: int, height: int):
        """Initialize sensor status panel."""
        super().__init__(width, height)
        self.add_title("SENSOR STATUS")

    def add_sensor_status(
        self,
        sensor_name: str,
        status: str,
        value: Optional[str] = None,
        y: int = 50,
        healthy: bool = True,
    ):
        """
        Add sensor status line.
        
        Args:
            sensor_name: Name of sensor
            status: Status string ("OK", "DISCONNECTED", etc.)
            value: Optional value display
            y: Y position
            healthy: Color indicator
        """
        color = (0, 255, 0) if healthy else (0, 0, 255)
        status_text = f"{sensor_name}: {status}"
        if value:
            status_text += f" ({value})"
        self.add_text(status_text, y=y, color=color)


class AlertSystem:
    """Alert and notification system"""

    def __init__(self):
        """Initialize alert system."""
        self.active_alerts = deque(maxlen=10)
        self.alert_timestamps = deque(maxlen=10)
        import time
        self.last_alert_time = time.time()

    def add_alert(self, message: str, level: str = "WARNING"):
        """
        Add alert.
        
        Args:
            message: Alert message
            level: "INFO", "WARNING", or "ERROR"
        """
        import time
        self.active_alerts.append(f"[{level}] {message}")
        self.alert_timestamps.append(time.time())

    def render_alerts(self, frame: np.ndarray, max_alerts: int = 3) -> np.ndarray:
        """
        Render alerts on frame.
        
        Args:
            frame: Input frame (BGR)
            max_alerts: Maximum alerts to display
            
        Returns:
            Frame with alerts rendered
        """
        result = frame.copy()
        h, w = result.shape[:2]
        
        import time
        now = time.time()
        
        # Filter expired alerts (>10 seconds old)
        alerts_to_show = []
        for i, alert in enumerate(self.active_alerts):
            if now - self.alert_timestamps[i] < 10.0:
                alerts_to_show.append(alert)
        
        # Draw alerts
        for i, alert in enumerate(alerts_to_show[-max_alerts:]):
            y = h - 30 - (i * 25)
            color = (0, 165, 255)  # Yellow for warning
            if "ERROR" in alert:
                color = (0, 0, 255)  # Red
            elif "INFO" in alert:
                color = (0, 255, 0)  # Green
            
            cv2.putText(
                result,
                alert,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
        
        return result


class CameraViewGrid:
    """Arrange multiple camera views in grid"""

    def __init__(self, grid_rows: int = 1, grid_cols: int = 2):
        """
        Initialize camera grid.
        
        Args:
            grid_rows: Number of rows
            grid_cols: Number of columns
        """
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.views = {}

    def add_view(self, name: str, frame: np.ndarray, row: int, col: int):
        """
        Add camera view to grid.
        
        Args:
            name: View name
            frame: Frame image
            row: Grid row
            col: Grid column
        """
        self.views[(row, col)] = frame

    def render(self, target_width: int = 1280, target_height: int = 720) -> np.ndarray:
        """
        Render grid layout.
        
        Args:
            target_width: Output width
            target_height: Output height
            
        Returns:
            Gridded output image
        """
        if not self.views:
            return np.zeros((target_height, target_width, 3), dtype=np.uint8)
        
        cell_width = target_width // self.grid_cols
        cell_height = target_height // self.grid_rows
        
        grid = np.zeros((target_height, target_width, 3), dtype=np.uint8)
        
        for (row, col), frame in self.views.items():
            if row >= self.grid_rows or col >= self.grid_cols:
                continue
            
            # Resize frame to fit cell
            resized = cv2.resize(frame, (cell_width, cell_height))
            
            # Place in grid
            y_start = row * cell_height
            x_start = col * cell_width
            grid[y_start : y_start + cell_height, x_start : x_start + cell_width] = resized
        
        return grid


class Visualizer:
    """Main visualization orchestrator"""

    def __init__(self):
        """Initialize visualizer."""
        self.alerts = AlertSystem()
        self.graph_renderer = GraphRenderer()

    def render_tracking_overlay(
        self,
        frame: np.ndarray,
        box: Optional[object] = None,
        control_signals: Optional[Tuple[float, float, float]] = None,
        confidence: float = 0.0,
    ) -> np.ndarray:
        """
        Render tracking information on frame.
        
        Args:
            frame: Input frame
            box: Detection bounding box
            control_signals: (control_x, control_y, control_z)
            confidence: Tracking confidence
            
        Returns:
            Frame with overlays
        """
        result = frame.copy()
        h, w = result.shape[:2]
        
        if box is None:
            return result
        
        # Get box coordinates
        try:
            xyxy = box.xyxy.cpu().numpy()[0]
            x1, y1, x2, y2 = map(int, xyxy)
        except:
            return result
        
        # Draw bounding box
        color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 3)
        
        # Center crosshair
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.drawMarker(
            result, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 25, 3
        )
        
        # Draw info
        cv2.putText(
            result,
            f"Conf: {confidence:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )
        
        return result

    def render_compass(
        self, frame: np.ndarray, heading_deg: float, x: int = None, y: int = None, radius: int = 40
    ) -> np.ndarray:
        """
        Render compass indicator.
        
        Args:
            frame: Input frame
            heading_deg: Current heading in degrees
            x: Center X coordinate (default: bottom-right)
            y: Center Y coordinate (default: bottom-right)
            radius: Compass radius
            
        Returns:
            Frame with compass
        """
        result = frame.copy()
        h, w = result.shape[:2]
        
        if x is None:
            x = w - 60
        if y is None:
            y = 60
        
        # Draw circle
        cv2.circle(result, (x, y), radius, (200, 200, 200), 1)
        
        # Draw heading line
        heading_rad = math.radians(heading_deg)
        ex = int(x + radius * math.cos(heading_rad))
        ey = int(y - radius * math.sin(heading_rad))
        cv2.line(result, (x, y), (ex, ey), (0, 255, 0), 2, cv2.LINE_AA)
        
        # North marker
        cv2.putText(
            result,
            "N",
            (x - 6, y - radius - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )
        
        return result

    def render_confidence_bars(
        self,
        frame: np.ndarray,
        confidences: Dict[str, float],
        x: int = 10,
        y: int = 50,
    ) -> np.ndarray:
        """
        Render confidence indicator bars.
        
        Args:
            frame: Input frame
            confidences: {"sensor_name": confidence_0_to_1, ...}
            x: Starting X position
            y: Starting Y position
            
        Returns:
            Frame with confidence bars
        """
        result = frame.copy()
        bar_width = 200
        bar_height = 20
        
        for i, (name, conf) in enumerate(confidences.items()):
            # Background
            cv2.rectangle(
                result,
                (x, y + i * 25),
                (x + bar_width, y + i * 25 + bar_height),
                (50, 50, 50),
                -1,
            )
            
            # Confidence bar
            fill_width = int(bar_width * min(max(conf, 0), 1))
            color = (0, 255, 0) if conf > 0.7 else (0, 165, 255) if conf > 0.4 else (0, 0, 255)
            cv2.rectangle(
                result,
                (x, y + i * 25),
                (x + fill_width, y + i * 25 + bar_height),
                color,
                -1,
            )
            
            # Label
            cv2.putText(
                result,
                f"{name}: {conf:.2f}",
                (x + 5, y + i * 25 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )
        
        return result
