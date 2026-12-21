from .configs import SurfaceConfig, ToolConfig, TOOLS, make_surface_preset, default_tool_for_surface, sample_randomized_surface_and_tool

try:
    from .ink_canvas import InkCanvas, InkMetrics
    from .scene_builder import build_g1_drawing_xml
    from .env_core import G1DrawSim, LEG_JOINTS, WAIST_JOINTS, LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS, LEFT_REVO2_JOINTS, RIGHT_REVO2_JOINTS
except ImportError:
    pass  # Headless ARM PC2 deployment (Pinocchio-only, no mujoco installed)

__all__ = [
    "SurfaceConfig", "ToolConfig", "TOOLS", "make_surface_preset", "default_tool_for_surface",
    "sample_randomized_surface_and_tool", "InkCanvas", "InkMetrics", "build_g1_drawing_xml",
    "G1DrawSim", "LEG_JOINTS", "WAIST_JOINTS", "LEFT_ARM_JOINTS", "RIGHT_ARM_JOINTS",
    "LEFT_REVO2_JOINTS", "RIGHT_REVO2_JOINTS",
]
