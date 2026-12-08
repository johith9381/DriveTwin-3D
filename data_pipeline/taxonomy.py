"""COCO traffic agent taxonomy and empirical width priors for scale-calibrated pinhole projection."""
from __future__ import annotations

DRIVETWIN_CLASSES: dict[int, str] = {
    0: "ego",
    1: "car",
    2: "truck",
    3: "bus",
    4: "motorcycle",
    5: "bicycle",
    6: "person",
}

# Maps Ultralytics YOLOv11 COCO class IDs -> DriveTwin class ID
COCO_TO_DRIVETWIN: dict[int, int] = {
    0: 6,  # person
    1: 5,  # bicycle
    2: 1,  # car
    3: 4,  # motorcycle
    5: 3,  # bus
    7: 2,  # truck
}

# Physical nominal object widths (meters) for pinhole scale calibration
# Subject to +/-10% and +/-20% sensitivity analysis; not ground-truth metric range.
CLASS_WIDTH_PRIORS_M: dict[str, float] = {
    "ego": 1.85,
    "car": 1.82,
    "truck": 2.45,
    "bus": 2.55,
    "motorcycle": 0.78,
    "bicycle": 0.62,
    "person": 0.50,
}

CLASS_COLORS_HEX: dict[str, str] = {
    "ego": "#007AFF",
    "car": "#007AFF",
    "truck": "#5856D6",
    "bus": "#5856D6",
    "motorcycle": "#FF9500",
    "bicycle": "#FF9500",
    "person": "#FF3B30",
}
