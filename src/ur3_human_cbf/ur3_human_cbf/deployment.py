"""Portable paths and site-specific camera calibration for the ROS 2 launches.

The repository does not bundle GPU-specific TensorRT engines. Paths here are
resolved relative to the installed ROS package (or the source checkout), not a
particular developer's home directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory, PackageNotFoundError


PACKAGE_NAME = "ur3_human_cbf"
ENGINE_NAME = "yolov8n-seg.engine"


def _package_share() -> Path | None:
    try:
        return Path(get_package_share_directory(PACKAGE_NAME))
    except PackageNotFoundError:
        return None


def default_engine() -> str:
    """Choose an explicit engine, then package/source models; never guess ~/ws.

    An explicit YOLO_ENGINE always wins (even if invalid), so an incorrect
    setting fails clearly instead of silently using a different engine.
    """
    user_engine = os.environ.get("YOLO_ENGINE")
    if user_engine:
        return str(Path(user_engine).expanduser().resolve())

    candidates = []
    share = _package_share()
    if share is not None:
        candidates.append(share / "models" / ENGINE_NAME)
    candidates.append(Path(__file__).resolve().parents[1] / "models" / ENGINE_NAME)

    for engine in candidates:
        if engine.is_file():
            return str(engine)
    # A useful missing-file path; point-cloud nodes perform the actual check.
    return str(candidates[0])


def load_camera_setup() -> dict:
    """Load the documented example or a user's local YAML override.

    Set UR3_CAMERA_CONFIG to an absolute path to your own calibrated setup.
    The example holds the original experimental transforms for reproducibility,
    but is not valid for an arbitrary lab or robot installation.
    """
    setting = os.environ.get("UR3_CAMERA_CONFIG")
    if setting:
        config_path = Path(setting).expanduser()
    else:
        share = _package_share()
        config_dir = share / "config" if share else Path(__file__).resolve().parents[1] / "config"
        config_path = config_dir / "camera_setup.example.yaml"

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Camera config not found: {config_path}. "
            "Copy config/camera_setup.example.yaml to a local YAML and set "
            "UR3_CAMERA_CONFIG=/absolute/path/to/that.yaml"
        )
    with config_path.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict):
        raise ValueError(f"Camera config must be a YAML mapping: {config_path}")

    for key in ("camera1", "camera2"):
        camera = settings.get(key)
        if not isinstance(camera, dict):
            raise ValueError(f"Missing camera config: {key} in {config_path}")
        if not str(camera.get("serial_no", "")).strip():
            raise ValueError(f"Missing {key}.serial_no in {config_path}")
        for name, expected in (("translation_xyz", 3), ("rotation_xyzw", 4)):
            coords = camera.get(name)
            if not isinstance(coords, list) or len(coords) != expected:
                raise ValueError(f"{key}.{name} must be a list of {expected} numbers")
            try:
                [float(x) for x in coords]
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{key}.{name} must contain numbers") from exc
        if not str(camera.get("child_frame", "")).strip():
            raise ValueError(f"Missing {key}.child_frame in {config_path}")
    if not str(settings.get("parent_frame", "")).strip():
        raise ValueError(f"Missing parent_frame in {config_path}")
    return settings


def camera_serial_argument(settings: dict, key: str) -> str:
    """RealSense's serial_no accepts the historically used quoted serial form."""
    value = str(settings[key]["serial_no"]).strip().strip("\"'")
    return f"'{value}'"


def camera_tf_arguments(settings: dict, key: str) -> list[str]:
    """Positional x y z qx qy qz qw parent child syntax (existing ROS launch)."""
    camera = settings[key]
    values = camera["translation_xyz"] + camera["rotation_xyzw"]
    return [*(str(x) for x in values), str(settings["parent_frame"]), str(camera["child_frame"])]
