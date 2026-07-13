"""Atmospheric transmission and turbulence effects.

Implements:
1. Beer-Lambert atmospheric transmittance (distance + visibility)
2. Path radiance (haze) addition
3. Turbulence point spread function (Cn2-dependent blur)

Based on Sections 4 and 5 of the technical report.
"""

import math

import numpy as np
from scipy import ndimage as ndi


def atmospheric_transmittance(
    distance_km: float,
    visibility_km: float = 15.0,
) -> float:
    """Compute Beer-Lambert atmospheric transmittance.

    Uses Koschmieder's formula: β = 3.912 / visibility_km

    Args:
        distance_km: Observation distance in km.
        visibility_km: Meteorological visibility in km.

    Returns:
        Transmittance τ in [0, 1].
    """
    if visibility_km <= 0:
        return 0.0
    beta = 3.912 / visibility_km
    tau = math.exp(-beta * distance_km)
    return max(0.0, min(1.0, tau))


def apply_atmospheric_transmission(
    image: np.ndarray,
    mask: np.ndarray,
    distance_km: float,
    visibility_km: float = 15.0,
    sky_brightness: float = 0.6,
    haze_color: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply atmospheric transmission loss and path radiance (haze).

    For the ship: L_out = L_ship * τ + L_haze * (1 - τ)
    For the background: similarly affected (but we apply globally)

    Args:
        image: (H, W) grayscale float64 in [0, 1].
        mask: (H, W) bool — True for ship pixels.
        distance_km: Observation distance in km.
        visibility_km: Visibility in km.
        sky_brightness: Sky/atmospheric radiance level [0, 1].
        haze_color: Haze color/brightness [0, 1].

    Returns:
        (transmitted_image, haze_map) where:
            transmitted_image: (H, W) with haze applied.
            haze_map: (H, W) the per-pixel haze added.
    """
    tau = atmospheric_transmittance(distance_km, visibility_km)
    haze = haze_color * (1.0 - tau)

    # Apply to entire image
    transmitted = image * tau + haze

    # Also transmit the sky background (affect non-ship areas too)
    # The sea background gets its own atmospheric effect
    result = np.clip(transmitted, 0.0, 1.0)
    haze_map = np.full_like(image, haze)

    return result, haze_map


def turbulence_psf_kernel(
    image_shape: tuple[int, int],
    cn2: float = 1e-14,
    distance_km: float = 5.0,
    pixel_scale: float = 1.0,
) -> np.ndarray:
    """Generate a turbulence PSF kernel for convolution.

    Uses a simplified Gaussian PSF model where:
    - Fried parameter r0 ∝ (Cn2 * distance)^(-3/5)
    - PSF sigma ∝ 1 / r0

    Args:
        image_shape: (H, W) of the output (for kernel placement).
        cn2: Refractive index structure constant.
        distance_km: Observation distance.
        pixel_scale: Pixel scaling factor.

    Returns:
        (kernel_h, kernel_w) normalized PSF kernel.
    """
    # Compute effective turbulence blur sigma
    # r0 ~ [0.423 * k^2 * Cn2 * R]^(-3/5)
    # Simplified: sigma ~ Cn2 * R * 1000 (empirical scaling)
    sigma = 0.5 + (cn2 / 1e-14) * (distance_km / 5.0) * 2.0 * pixel_scale
    sigma = min(sigma, 20.0)

    # Kernel size: 6 sigma + 1 (odd)
    k_size = max(3, int(6 * sigma + 1))
    if k_size % 2 == 0:
        k_size += 1

    # Generate Gaussian kernel
    center = k_size // 2
    kernel = np.zeros((k_size, k_size), dtype=np.float64)
    for i in range(k_size):
        for j in range(k_size):
            dx = i - center
            dy = j - center
            kernel[i, j] = math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))

    kernel = kernel / kernel.sum()
    return kernel


def apply_turbulence_blur(
    image: np.ndarray,
    cn2: float = 1e-14,
    distance_km: float = 5.0,
    pixel_scale: float = 1.0,
) -> np.ndarray:
    """Apply turbulence-induced blur via PSF convolution.

    Args:
        image: (H, W) grayscale float64 in [0, 1].
        cn2: Turbulence strength (Cn²).
        distance_km: Observation distance.
        pixel_scale: Pixel scale factor.

    Returns:
        (H, W) turbulence-blurred image.
    """
    kernel = turbulence_psf_kernel(image.shape, cn2, distance_km, pixel_scale)
    blurred = ndi.convolve(image, kernel, mode='reflect')
    return blurred


def apply_atmospheric_and_turbulence(
    ship: np.ndarray,
    ship_mask: np.ndarray,
    background: np.ndarray,
    distance_km: float,
    visibility_km: float = 15.0,
    cn2: float = 1e-14,
    pixel_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply full atmospheric effects: transmission + turbulence.

    Args:
        ship: (H, W) ship image placed on canvas.
        ship_mask: (H, W) ship mask.
        background: (H, W) sea background.
        distance_km: Observation distance.
        visibility_km: Visibility.
        cn2: Turbulence strength.
        pixel_scale: Pixel scale.

    Returns:
        (composite, haze_map, turbulence_map):
            composite: (H, W) image with atmosphere applied.
            haze_map: (H, W) haze added per pixel.
            turbulence_map: (H, W) turbulence-only effect.
    """
    tau = atmospheric_transmittance(distance_km, visibility_km)
    haze_level = 0.5 * (1.0 - tau)

    # Composite ship + background
    composite = np.where(ship_mask > 0.5, ship, background)

    # Apply atmospheric transmission (haze)
    hazed = composite * tau + haze_level
    hazed = np.clip(hazed, 0.0, 1.0)
    haze_map = np.full_like(composite, haze_level)

    # Apply turbulence blur globally
    turbulent = apply_turbulence_blur(hazed, cn2, distance_km, pixel_scale)
    turb_diff = turbulent - hazed  # for visualization

    return hazed, haze_map, turb_diff
