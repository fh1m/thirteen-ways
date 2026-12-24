"""Panel rendering components for dashboard"""

import cv2
import numpy as np
import math
from collections import deque
from typing import Optional, Dict, Tuple
from control.pid_controller import PIDController


class PanelRenderer:
    """Render various dashboard panels"""
    
    @staticmethod
    def draw_mini_graph(width, height, data, color, title, y_range=None):
        """Draw a mini line graph"""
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
        
        # Borders
        margin = 5
        cv2.rectangle(
            graph, (margin, 20), (width - margin, height - margin), (80, 80, 80), 1
        )
        
        # Plot area
        plot_height = height - 25 - margin
        plot_width = width - 2 * margin
        data_list = list(data)
        
        if y_range is None:
            y_min, y_max = min(data_list), max(data_list)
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
    def draw_pid_components(width, height, pid_controller: PIDController):
        """Visualize PID P, I, D components"""
        panel = np.ones((height, width, 3), dtype=np.uint8) * 30
        cv2.putText(
            panel,
            "PID Components",
            (5, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )
        
        y_offset = 30
        bar_height = 15
        max_width = width - 100
        
        # X-axis PID
        p_val = abs(pid_controller.p_term)
        i_val = abs(pid_controller.i_term)
        d_val = abs(pid_controller.d_term)
        max_val = max(p_val, i_val, d_val, 0.1)
        
        cv2.putText(
            panel,
            "P:",
            (5, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
        )
        p_width = int((p_val / max_val) * max_width)
        cv2.rectangle(
            panel, (25, y_offset - 10), (25 + p_width, y_offset), (0, 255, 0), -1
        )
        cv2.putText(
            panel,
            f"{pid_controller.p_term:+.3f}",
            (width - 65, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )
        
        y_offset += 20
        cv2.putText(
            panel,
            "I:",
            (5, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
        )
        i_width = int((i_val / max_val) * max_width)
        cv2.rectangle(
            panel, (25, y_offset - 10), (25 + i_width, y_offset), (0, 150, 255), -1
        )
        cv2.putText(
            panel,
            f"{pid_controller.i_term:+.3f}",
            (width - 65, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )
        
        y_offset += 20
        cv2.putText(
            panel,
            "D:",
            (5, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
        )
        d_width = int((d_val / max_val) * max_width)
        cv2.rectangle(
            panel, (25, y_offset - 10), (25 + d_width, y_offset), (255, 0, 150), -1
        )
        cv2.putText(
            panel,
            f"{pid_controller.d_term:+.3f}",
            (width - 65, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            (200, 200, 200),
            1,
        )
        
        y_offset += 25
        cv2.line(panel, (5, y_offset), (width - 5, y_offset), (80, 80, 80), 1)
        y_offset += 15
        
        # Total output
        total_output = pid_controller.p_term + pid_controller.i_term + pid_controller.d_term
        cv2.putText(
            panel,
            "Total:",
            (5, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            panel,
            f"{total_output:+.3f}",
            (width - 65, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 255),
            1,
        )
        
        return panel
    
    @staticmethod
    def create_large_side_panel(
        total_height,
        control_history: Dict[str, deque],
        cv_pose_history: Dict[str, deque],
        flow_speed_history: deque,
        pid_controller: PIDController,
        title="CAM"
    ):
        """Large side panel with organized PID and Pure CV graphs"""
        panel_width = 320
        panel = np.ones((total_height, panel_width, 3), dtype=np.uint8) * 20
        y = 10
        x_left = 10
        inner_w = panel_width - 20
        
        def place_block(block_img, desired_h):
            nonlocal y
            if y >= total_height:
                return
            available_h = max(0, total_height - y)
            if available_h == 0:
                return
            h_use = min(desired_h, available_h)
            if block_img.shape[1] != inner_w or block_img.shape[0] != h_use:
                block_img = cv2.resize(block_img, (inner_w, h_use))
            panel[y : y + h_use, x_left : x_left + inner_w] = block_img
            y += h_use + 10
        
        cv2.putText(
            panel,
            f"{title} - PID & PURE CV",
            (10, y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        y += 30
        
        # Row 1: Control X and Y
        g_h = 110
        gx = PanelRenderer.draw_mini_graph(
            inner_w, g_h, control_history["x"], (0, 100, 255), "Control X", (-1.2, 1.2)
        )
        place_block(gx, g_h)
        
        gy = PanelRenderer.draw_mini_graph(
            inner_w, g_h, control_history["y"], (0, 255, 100), "Control Y", (-1.2, 1.2)
        )
        place_block(gy, g_h)
        
        # Row 2: Control Z and PID components
        gz = PanelRenderer.draw_mini_graph(
            inner_w, g_h, control_history["z"], (255, 100, 0), "Control Z", (-1.2, 1.2)
        )
        place_block(gz, g_h)
        
        pid_comp_h = 130
        pid_comp = PanelRenderer.draw_pid_components(inner_w, pid_comp_h, pid_controller)
        place_block(pid_comp, pid_comp_h)
        
        # Row 3: Pure CV Yaw delta and Heading
        cv_yaw = PanelRenderer.draw_mini_graph(
            inner_w, g_h, cv_pose_history["yaw"], (0, 200, 255), "Yaw d (deg)", None
        )
        place_block(cv_yaw, g_h)
        
        cv_head = PanelRenderer.draw_mini_graph(
            inner_w, g_h, cv_pose_history["heading"], (0, 255, 200), "Heading (deg)", None
        )
        place_block(cv_head, g_h)
        
        # Optional: Flow speed and Roll
        cv_flow = PanelRenderer.draw_mini_graph(
            inner_w, 90, flow_speed_history, (255, 200, 0), "Flow Speed (px)", None
        )
        place_block(cv_flow, 90)
        
        cv_roll = PanelRenderer.draw_mini_graph(
            inner_w, 90, cv_pose_history["roll"], (200, 255, 0), "Roll (deg)", None
        )
        place_block(cv_roll, 90)
        
        return panel
    
    @staticmethod
    def create_bottom_panel_multi(
        frame_width,
        control_history: Dict[str, deque],
        cv_pose_history: Dict[str, deque],
        other_tracker_data=None
    ):
        """Bottom panel aggregating control and pure-CV cues for up to two cameras"""
        panel_height = 220
        panel = np.ones((panel_height, frame_width, 3), dtype=np.uint8) * 25
        section_w = frame_width // (2 if other_tracker_data else 1)
        
        trackers_data = (
            [(control_history, cv_pose_history, "Cam1"), other_tracker_data]
            if other_tracker_data
            else [(control_history, cv_pose_history, "Cam1")]
        )
        
        x_offset = 0
        for trk_data in trackers_data:
            if trk_data is None:
                continue
            
            # Unpack tuple: (control_history, cv_pose_history, title)
            if isinstance(trk_data, tuple) and len(trk_data) == 3:
                ctrl_hist, cv_hist, title = trk_data
            else:
                # Fallback for unexpected format
                continue
            
            cv2.putText(
                panel,
                f"{title} - CONTROL",
                (x_offset + 10, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            
            ctrl_graph = PanelRenderer.draw_mini_graph(
                section_w - 20,
                90,
                ctrl_hist["x"],
                (0, 100, 255),
                "Ctrl X",
                (-1.2, 1.2),
            )
            panel[25 : 25 + 90, x_offset + 10 : x_offset + 10 + (section_w - 20)] = ctrl_graph
            
            ctrl_graph_y = PanelRenderer.draw_mini_graph(
                section_w - 20,
                90,
                ctrl_hist["y"],
                (0, 255, 100),
                "Ctrl Y",
                (-1.2, 1.2),
            )
            panel[120 : 120 + 90, x_offset + 10 : x_offset + 10 + (section_w - 20)] = ctrl_graph_y
            
            # Right side within section: Pure CV graphs
            inner_w = section_w - 20
            col_w = (inner_w // 2) - 5
            cv2.putText(
                panel,
                "Pure CV",
                (x_offset + inner_w // 2 + 10, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            
            yaw_g = PanelRenderer.draw_mini_graph(
                col_w,
                90,
                cv_hist["yaw"],
                (0, 200, 255),
                "Yaw d (deg)",
                None,
            )
            panel[
                25 : 25 + 90,
                x_offset + inner_w // 2 + 10 : x_offset + inner_w // 2 + 10 + col_w,
            ] = yaw_g
            
            head_g = PanelRenderer.draw_mini_graph(
                col_w,
                90,
                cv_hist["heading"],
                (0, 255, 200),
                "Heading (deg)",
                None,
            )
            panel[
                120 : 120 + 90,
                x_offset + inner_w // 2 + 10 : x_offset + inner_w // 2 + 10 + col_w,
            ] = head_g
            
            x_offset += section_w
        
        # Divider between cams
        if other_tracker_data:
            cv2.line(
                panel,
                (frame_width // 2, 0),
                (frame_width // 2, panel_height),
                (60, 60, 60),
                2,
            )
        
        return panel
    
    @staticmethod
    def create_fusion_panel(
        width,
        height,
        front_heading: Optional[float],
        front_conf: float,
        down_heading: Optional[float],
        down_conf: float,
        heading_history_down: deque
    ):
        """Fuse front and down camera nav into stable quaternion-based heading and display"""
        from fusion.quaternion_fusion import QuaternionFusion
        
        panel = np.ones((height, width, 3), dtype=np.uint8) * 28
        cv2.putText(
            panel, "FUSION (Front + Down)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
        )
        
        # Fuse headings
        fused_yaw, fused_text = QuaternionFusion.fuse_headings(
            front_heading, front_conf, down_heading, down_conf
        )
        
        cv2.putText(panel, fused_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 200), 1)
        
        # Small graphs: front vs down headings
        graph_w = width // 2 - 20
        graph_h = height - 70
        
        # Front graph
        front_hist = deque(maxlen=50)
        if front_heading is not None:
            front_hist.extend([front_heading for _ in range(10)])
        g_front = PanelRenderer.draw_mini_graph(
            graph_w, graph_h, front_hist, (0, 200, 255), "Front Heading (deg)", None
        )
        panel[60 : 60 + graph_h, 10 : 10 + graph_w] = g_front
        
        # Down graph
        g_down = PanelRenderer.draw_mini_graph(
            graph_w, graph_h, heading_history_down, (0, 255, 150), "Down Heading (deg)", None
        )
        panel[60 : 60 + graph_h, 20 + graph_w : 20 + graph_w + graph_w] = g_down
        
        return panel

