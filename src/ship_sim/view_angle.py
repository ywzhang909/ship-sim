"""View angle selection and interpolation.

The dataset has 19 photos from 0° (bow) to 180° (stern) in 10° steps.
For azimuth 0-180° we use the lab photos directly.
For azimuth 180-360° we mirror the corresponding 0-180° views
(starboard = port symmetry).
"""

from typing import Optional

import numpy as np
from scipy import ndimage as ndi

from ship_sim.segmentation import get_all_angle_ships


# Cache of pre-extracted ships (lazy-loaded)
_ship_cache: Optional[dict[int, tuple[np.ndarray, np.ndarray, tuple]]] = None


def _get_cache(padding: int = 20):
    global _ship_cache
    if _ship_cache is None:
        _ship_cache = get_all_angle_ships(padding=padding)
    return _ship_cache


def get_ship_at_angle(
    azimuth_deg: float,
    padding: int = 20,
    manual_angle_override: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Get the ship image and mask for the given azimuth angle.

    For angles 0-180°, selects from lab photos (with interpolation between
    adjacent 10° steps). For angles 180-360°, mirrors the corresponding
    0-180° view.

    Args:
        manual_angle_override: When set, uses this exact lab photo angle
            (0-180 in 10° steps) instead of interpolating from azimuth_deg.

    Returns:
        ship_img: (H, W) float64 — ship pixel values, 0 elsewhere.
        mask: (H, W) bool — ship region.
    """
    cache = _get_cache(padding)

    # If manual override is set, use that exact angle (must be in cache keys)
    if manual_angle_override is not None:
        # Clamp to valid range
        angle = max(0, min(180, manual_angle_override))
        angle = (angle // 10) * 10  # snap to 10° step
        ship, mask, _ = cache[angle]
        return ship, mask

    # Normalize azimuth to [0, 360)
    azimuth = azimuth_deg % 360.0

    # For angles > 180, mirror (port/starboard symmetry)
    if azimuth > 180.0:
        azimuth = 360.0 - azimuth
        flip_h = True
    else:
        flip_h = False

    # Get the two nearest angles
    angle_low = int(np.floor(azimuth / 10.0)) * 10
    angle_high = int(np.ceil(azimuth / 10.0)) * 10
    angle_low = max(0, min(180, angle_low))
    angle_high = max(0, min(180, angle_high))

    if angle_low == angle_high:
        # Exact match
        ship, mask, _ = cache[angle_low]
    else:
        # Interpolate between two angles
        weight = (azimuth - angle_low) / (angle_high - angle_low)
        ship_low, mask_low, _ = cache[angle_low]
        ship_high, mask_high, _ = cache[angle_high]

        # Pad to same size for blending
        h = max(ship_low.shape[0], ship_high.shape[0])
        w = max(ship_low.shape[1], ship_high.shape[1])
        ship_low_pad = np.zeros((h, w), dtype=np.float64)
        mask_low_pad = np.zeros((h, w), dtype=bool)
        ship_high_pad = np.zeros((h, w), dtype=np.float64)
        mask_high_pad = np.zeros((h, w), dtype=bool)
        ship_low_pad[:ship_low.shape[0], :ship_low.shape[1]] = ship_low
        mask_low_pad[:mask_low.shape[0], :mask_low.shape[1]] = mask_low
        ship_high_pad[:ship_high.shape[0], :ship_high.shape[1]] = ship_high
        mask_high_pad[:mask_high.shape[0], :mask_high.shape[1]] = mask_high

        # Blend
        ship = (1.0 - weight) * ship_low_pad + weight * ship_high_pad
        mask = (1.0 - weight) * mask_low_pad.astype(np.float64) + weight * mask_high_pad.astype(np.float64)
        mask = mask > 0.5  # threshold blended mask

    if flip_h:
        ship = np.fliplr(ship)
        mask = np.fliplr(mask)

    return ship, mask


def place_ship_on_canvas(
    ship: np.ndarray,
    mask: np.ndarray,
    canvas_width: int,
    canvas_height: int,
    horizon_y: float = 0.4,
    ship_scale: float = 1.0,
    x_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Place the ship onto a larger canvas at the horizon line.

    The ship is positioned near the horizon with optional scaling.

    Args:
        ship: (H_s, W_s) ship pixel values.
        mask: (H_s, W_s) ship mask.
        canvas_width: Output canvas width.
        canvas_height: Output canvas height.
        horizon_y: Horizon position as fraction of canvas height (0-1).
        ship_scale: Scale factor for the ship (1.0 = original size).
        x_offset: Horizontal offset (-1 to 1, 0 = center).

    Returns:
        ship_canvas: (canvas_height, canvas_width) ship pixels placed.
        mask_canvas: (canvas_height, canvas_width) bool mask.
    """
    # Scale the ship
    if ship_scale != 1.0:
        new_h = max(1, int(ship.shape[0] * ship_scale))
        new_w = max(1, int(ship.shape[1] * ship_scale))
        zoom = (new_h / ship.shape[0], new_w / ship.shape[1])
        ship = ndi.zoom(ship, zoom, order=1)
        mask = ndi.zoom(mask.astype(np.float64), zoom, order=0) > 0.5

    h_s, w_s = ship.shape
    ship_canvas = np.zeros((canvas_height, canvas_width), dtype=np.float64)
    mask_canvas = np.zeros((canvas_height, canvas_width), dtype=bool)

    # Horizon position (where ship bottom sits)
    horizon_pixel = int(canvas_height * horizon_y)

    # Position: ship sits on/above the horizon
    y_start = horizon_pixel - h_s
    x_center = int(canvas_width // 2 + x_offset * canvas_width * 0.3)
    x_start = x_center - w_s // 2

    # Clip to canvas bounds
    y_start = max(0, y_start)
    x_start = max(0, x_start)
    y_end = min(canvas_height, y_start + h_s)
    x_end = min(canvas_width, x_start + w_s)

    ship_h = y_end - y_start
    ship_w = x_end - x_start

    ship_canvas[y_start:y_end, x_start:x_end] = ship[:ship_h, :ship_w]
    mask_canvas[y_start:y_end, x_start:x_end] = mask[:ship_h, :ship_w]

    return ship_canvas, mask_canvas
