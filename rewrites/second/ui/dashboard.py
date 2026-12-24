"""Dashboard orchestrator combining all UI components"""

import cv2
import numpy as np
from typing import Optional
from .panels import PanelRenderer


class Dashboard:
    """Main dashboard orchestrator"""
    
    def __init__(self):
        self.panel_renderer = PanelRenderer()
    
    def create_dashboard(
        self,
        dl_view_1,
        cv_view_1,
        tracker1_data,
        dl_view_2=None,
        cv_view_2=None,
        tracker2_data=None,
    ):
        """Create complete dashboard layout"""
        # Build grid
        if dl_view_2 is not None and cv_view_2 is not None:
            # Dual camera: 2x2 grid
            row1 = np.hstack([
                dl_view_1,
                cv2.resize(cv_view_1, (dl_view_1.shape[1], dl_view_1.shape[0])),
            ])
            row2 = np.hstack([
                dl_view_2,
                cv2.resize(cv_view_2, (dl_view_2.shape[1], dl_view_2.shape[0])),
            ])
            
            # Align row widths
            if row1.shape[1] != row2.shape[1]:
                target_w = min(row1.shape[1], row2.shape[1])
                row1 = cv2.resize(row1, (target_w, row1.shape[0]))
                row2 = cv2.resize(row2, (target_w, row2.shape[0]))
            
            grid = np.vstack([row1, row2])
        else:
            # Single camera: 1x2 grid
            grid = np.hstack([
                dl_view_1,
                cv2.resize(cv_view_1, (dl_view_1.shape[1], dl_view_1.shape[0])),
            ])
        
        # Add side panels
        left_panel = self.panel_renderer.create_large_side_panel(
            grid.shape[0],
            tracker1_data["control_history"],
            tracker1_data["cv_pose_history"],
            tracker1_data["flow_speed_history"],
            tracker1_data["pid_controller"],
            title="Cam1"
        )
        
        if tracker2_data:
            right_panel = self.panel_renderer.create_large_side_panel(
                grid.shape[0],
                tracker2_data["control_history"],
                tracker2_data["cv_pose_history"],
                tracker2_data["flow_speed_history"],
                tracker2_data["pid_controller"],
                title="Cam2"
            )
        else:
            # Mirror left panel for visual balance
            right_panel = self.panel_renderer.create_large_side_panel(
                grid.shape[0],
                tracker1_data["control_history"],
                tracker1_data["cv_pose_history"],
                tracker1_data["flow_speed_history"],
                tracker1_data["pid_controller"],
                title="Cam1"
            )
        
        grid_with_sides = np.hstack([left_panel, grid, right_panel])
        
        # Bottom panels
        bottom_panel = self.panel_renderer.create_bottom_panel_multi(
            grid_with_sides.shape[1],
            tracker1_data["control_history"],
            tracker1_data["cv_pose_history"],
            other_tracker_data=(
                (tracker2_data["control_history"], tracker2_data["cv_pose_history"], "Cam2")
                if tracker2_data
                else None
            ),
        )
        
        # Fusion panel
        fusion_panel = self.panel_renderer.create_fusion_panel(
            grid_with_sides.shape[1],
            140,
            tracker1_data["front_heading"],
            tracker1_data["front_conf"],
            tracker1_data.get("down_heading"),
            tracker1_data.get("down_conf", 0.0),
            tracker1_data.get("heading_history_down", []),
        )
        
        # Combine everything
        final_output = np.vstack([grid_with_sides, fusion_panel, bottom_panel])
        
        return final_output

