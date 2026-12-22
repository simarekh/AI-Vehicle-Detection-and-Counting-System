from pathlib import Path
from typing import Dict, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def normalize_class_name(name: str) -> str:
    return "".join(character for character in str(name).lower() if character.isalnum())


def vehicle_display_name(name: str) -> str:
    normalized = normalize_class_name(name)
    return {
        "car": "Cars",
        "cars": "Cars",
        "bus": "Buses",
        "buses": "Buses",
        "truck": "Trucks",
        "trucks": "Trucks",
        "motorcycle": "Motorcycles",
        "motorcycles": "Motorcycles",
        "motorbike": "Motorcycles",
    }.get(normalized, str(name))


def model_relative_counts(model_names: Dict[int, str]) -> Dict[str, int]:
    counts = {"Cars": 0, "Buses": 0, "Trucks": 0, "Motorcycles": 0}
    for name in model_names.values():
        display_name = vehicle_display_name(name)
        if display_name in counts:
            counts[display_name] = 0
    return counts


def resolve_project_path(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path


def crossing_direction(previous_y: float, current_y: float, line_y: float) -> Optional[str]:
    """Return the vertical direction of a crossing across a horizontal line."""
    if previous_y < line_y <= current_y:
        return "down"
    if previous_y > line_y >= current_y:
        return "up"
    return None


def is_allowed_crossing(
    previous_y: float,
    current_y: float,
    line_y: float,
    direction: str,
) -> Optional[str]:
    crossed_direction = crossing_direction(previous_y, current_y, line_y)
    if crossed_direction is None:
        return None
    if direction in {"both", crossed_direction}:
        return crossed_direction
    return None


def frame_timestamp_seconds(frame_number: int, fps: float) -> float:
    """Convert source frame number to a timestamp using the source FPS."""
    if fps <= 0:
        return 0.0
    return round(frame_number / fps, 3)
