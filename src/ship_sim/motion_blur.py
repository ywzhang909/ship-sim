"""Motion blur from ship speed.

Implements velocity-dependent linear motion blur.
Based on Section 7.2 of the technical report.
"""

import math

import numpy as np
from scipy import ndimage as ndi


def motion_blur_kernel(
    length: float,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Generate a linear motion blur kernel.

    Args:
        length: Blur length in pixels (odd kernel size).
        angle_deg: Blur direction in degrees (0 = horizontal, 90 = vertical).

    Returns:
        (k_size, k_size) normalized motion blur kernel.
    """
    if length < 1.0:
        # No blur
        return np.array([[1.0]], dtype=np.float64)

    # Odd kernel size
    k_size = int(max(3, round(length)))
    if k_size % 2 == 0:
        k_size += 1
    center = k_size // 2

    kernel = np.zeros((k_size, k_size), dtype=np.float64)
    angle_rad = math.radians(angle_deg)

    # Draw a line in the kernel
    half = (k_size - 1) / 2.0
    for i in range(k_size):
        for j in range(k_size):
            # Distance from center along the blur direction
            dx = j - center
            dy = i - center
            # Project onto blur direction
            proj = dx * math.cos(angle_rad) + dy * math.sin(angle_rad)
            perp = -dx * math.sin(angle_rad) + dy * math.cos(angle_rad)

            # Value is 1 if within half-length along direction and close to center
            if abs(proj) <= half and abs(perp) <= 0.5:
                kernel[i, j] = 1.0

    # If kernel is all zeros (shouldn't happen), return identity
    if kernel.sum() <= 0:
        kernel[center, center] = 1.0
    else:
        kernel = kernel / kernel.sum()

    return kernel


def apply_motion_blur(
    image: np.ndarray,
    blur_length: float,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Apply motion blur to an image.

    Args:
        image: (H, W) grayscale float64 in [0, 1].
        blur_length: Blur kernel length in pixels.
        angle_deg: Blur direction in degrees.

    Returns:
        (H, W) motion-blurred image.
    """
    if blur_length < 0.5:
        return image.copy()

    kernel = motion_blur_kernel(blur_length, angle_deg)
    # Pad image for convolution with large kernel
    return ndi.convolve(image, kernel, mode='reflect')
