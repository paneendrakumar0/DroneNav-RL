"""Helpers for locating files shipped with the simulator."""

from pathlib import Path


_ASSET_DIRECTORY = Path(__file__).resolve().parents[1] / "assets"


def asset_path(filename: str) -> Path:
    """Return the path to a packaged asset."""
    if Path(filename).name != filename:
        raise ValueError(f"Expected an asset filename, got {filename!r}")

    path = _ASSET_DIRECTORY / filename
    if not path.is_file():
        raise FileNotFoundError(f"Simulator asset not found: {filename}")
    return path
