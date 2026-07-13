"""Ship target segmentation from lab turntable photos.

The lab photos (dataset/实验室照片/degXXX.bmp) show a ship model on a gray
radial-gradient background. This module segments the ship from the background
using background modeling and adaptive thresholding.
"""

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


_DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset" / "实验室照片"


def load_lab_photo(angle_deg: int) -> np.ndarray:
    """Load a lab photo at the specified angle (0-180, step 10).

    Returns (256, 320) grayscale float64 array in [0, 1].
    """
    if angle_deg % 10 != 0:
        angle_deg = round(angle_deg / 10) * 10
    angle_deg = max(0, min(180, angle_deg))
    fname = f"deg{angle_deg:03d}.bmp"
    fpath = _DATASET_DIR / fname
    if not fpath.exists():
        raise FileNotFoundError(f"Lab photo not found: {fpath}")
    img = Image.open(fpath).convert("L")
    arr = np.array(img, dtype=np.float64) / 255.0
    return arr


def _estimate_background(image: np.ndarray, filter_size: int = 51) -> np.ndarray:
    """Estimate smooth turntable background via median + Gaussian.

    The lab background is a gray radial gradient. We use a heavy median
    filter to remove the dark ship, then Gaussian blur for smoothness.
    """
    bg = ndi.median_filter(image, size=filter_size)
    bg = ndi.gaussian_filter(bg, sigma=filter_size / 4.0)
    return bg


def segment_ship(image: np.ndarray, threshold: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
    """Segment the ship from the lab photo background.

    Args:
        image: (H, W) grayscale float64 in [0, 1].
        threshold: Manual threshold. If None, auto-detected.

    Returns:
        ship_pixels: (H, W) float64 — ship values, 0 elsewhere.
        mask: (H, W) bool — True where ship is.
    """
    bg = _estimate_background(image)
    diff = bg - image  # ship is darker → positive diff

    if threshold is None:
        flat = np.sort(diff.flatten())
        thresh_val = np.percentile(flat, 85)
        threshold = max(thresh_val, 0.02)
    else:
        thresh_val = threshold

    mask = diff > thresh_val

    # Morphological cleanup
    mask = ndi.binary_closing(mask, structure=np.ones((3, 3)), iterations=2)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)), iterations=1)

    # Keep largest connected component
    labeled, num_features = ndi.label(mask)
    if num_features > 0:
        sizes = ndi.sum(mask, labeled, range(1, num_features + 1))
        mask = labeled == (np.argmax(sizes) + 1)

    ship_pixels = np.where(mask, image, 0.0)
    return ship_pixels, mask


def extract_ship_with_padding(
    angle_deg: int, padding: int = 20, threshold: Optional[float] = None
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Load, segment, and crop the ship with padding.

    Returns:
        (ship_cropped, mask_cropped, bbox) where bbox = (rmin, rmax, cmin, cmax).
    """
    image = load_lab_photo(angle_deg)
    ship_pixels, mask = segment_ship(image, threshold)

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    rmin = max(0, rmin - padding)
    rmax = min(mask.shape[0] - 1, rmax + padding)
    cmin = max(0, cmin - padding)
    cmax = min(mask.shape[1] - 1, cmax + padding)

    bbox = (rmin, rmax, cmin, cmax)
    return (
        ship_pixels[rmin:rmax + 1, cmin:cmax + 1].copy(),
        mask[rmin:rmax + 1, cmin:cmax + 1].copy(),
        bbox,
    )


def get_all_angle_ships(
    padding: int = 20, threshold: Optional[float] = None
) -> dict[int, tuple[np.ndarray, np.ndarray, tuple]]:
    """Pre-extract ship at all 19 angles (0-180, step 10)."""
    return {angle: extract_ship_with_padding(angle, padding, threshold)
            for angle in range(0, 181, 10)}
