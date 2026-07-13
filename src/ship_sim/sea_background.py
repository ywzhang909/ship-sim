"""Procedural sea background generation.

Generates realistic sea surface images procedurally using:
- FFT-based wave height maps
- Simple Fresnel-like reflection model
- Sky gradient with sun elevation
- Directional wave patterns
"""

import math
from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from numpy.fft import fft2, ifft2, fftfreq, fftshift


# ---------------------------------------------------------------------------
# FFT-based wave height map
# ---------------------------------------------------------------------------
def _generate_wave_spectrum(
    shape: tuple[int, int],
    wind_speed_ms: float = 8.0,
    wave_direction_deg: float = 45.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate an ocean wave height map using a JONSWAP-like spectrum.

    Uses an FFT-based approach:
    1. Create a directional wave spectrum in frequency domain
    2. Add random phase
    3. Inverse FFT to get height field

    Args:
        shape: (height, width) of output.
        wind_speed_ms: Wind speed at 10m in m/s.
        wave_direction_deg: Dominant wave direction in degrees.
        seed: Random seed.

    Returns:
        (H, W) float64 height map (normalized).
    """
    rng = np.random.RandomState(seed)
    h, w = shape

    # Frequency grid
    kx = fftfreq(w) * 2 * np.pi
    ky = fftfreq(h) * 2 * np.pi
    kxx, kyy = np.meshgrid(kx, ky)
    k = np.sqrt(kxx**2 + kyy**2)
    k[0, 0] = 1e-10

    g = 9.81
    U = max(wind_speed_ms, 1.0)

    # Pierson-Moskowitz spectrum
    alpha = 0.0081
    S = (alpha / (2.0 * k**4)) * np.exp(-1.25 * (g / (U**2 * k))**2)

    # Directional spreading: cos^2
    wave_dir_rad = np.deg2rad(wave_direction_deg)
    cos_theta = np.cos(np.arctan2(kyy, kxx) - wave_dir_rad)
    D = np.maximum(cos_theta, 0.0)**2
    D = D / (np.mean(D) + 1e-10)

    S_dir = S * D

    # Random complex amplitudes
    real_part = rng.randn(h, w) * np.sqrt(S_dir / 2.0)
    imag_part = rng.randn(h, w) * np.sqrt(S_dir / 2.0)
    complex_amp = real_part + 1j * imag_part

    # IFFT to get height field
    height = np.real(ifft2(fftshift(complex_amp) * (h * w)))
    height = height / (np.std(height) + 1e-10)

    return height


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------
def generate_sea_surface(
    height: int,
    width: int,
    wind_speed_ms: float = 8.0,
    sea_state: int = 3,
    sun_elevation_deg: float = 45.0,
    wave_direction_deg: float = 45.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a procedural grayscale sea surface image.

    Creates sky (upper portion) and sea (lower portion) with:
    - Sky gradient based on sun elevation
    - Horizon haze blending
    - FFT-based wave height map
    - Sun glint (simplified Cox-Munk)

    Args:
        height: Output image height in pixels.
        width: Output image width in pixels.
        wind_speed_ms: Wind speed at 10m in m/s [0, 20].
        sea_state: Beaufort sea state [0-6].
        sun_elevation_deg: Sun elevation in degrees [0, 90].
        wave_direction_deg: Wave direction in degrees.
        seed: Random seed.

    Returns:
        (H, W) float64 grayscale image in [0, 1].
    """
    # Vertical coordinate
    yy = np.arange(height, dtype=np.float64)[:, None] / height

    # Horizon position
    horizon_frac = 0.35
    horizon_px = int(height * horizon_frac)

    # --- Sky ---
    sun_rad = math.radians(sun_elevation_deg)
    sky_brightness = 0.25 + 0.55 * math.sin(sun_rad)
    sky_mask = yy < horizon_frac
    sky_h = yy / horizon_frac
    sky_val = sky_brightness * (0.3 + 0.7 * sky_h)
    sky = np.where(sky_mask, sky_val, 0.0)

    # --- Sea surface ---
    wind_effective = max(wind_speed_ms, 2.0)
    wave_map = _generate_wave_spectrum(
        (height, width), wind_speed_ms=wind_effective,
        wave_direction_deg=wave_direction_deg, seed=seed,
    )

    # Smooth and scale
    wave_map = ndi.gaussian_filter(wave_map, sigma=2.0, mode='reflect')
    wave_amp = 0.03 + 0.025 * sea_state
    sea_surface = wave_map * wave_amp

    sea_base = 0.08 + 0.04 * sea_state
    sea = sea_base + sea_surface

    # --- Sun glint ---
    if sun_elevation_deg > 5.0:
        glint_strength = max(0.0, 0.35 - 0.012 * wind_speed_ms)
        slope_x = ndi.sobel(wave_map, axis=1) * wave_amp
        slope_y = ndi.sobel(wave_map, axis=0) * wave_amp

        sun_angle_rad = math.radians(wave_direction_deg + 45)
        cos_s = math.cos(sun_angle_rad)
        sin_s = math.sin(sun_angle_rad)

        slope_mag = np.sqrt(slope_x**2 + slope_y**2) + 1e-10
        alignment = (slope_x * cos_s + slope_y * sin_s) / slope_mag
        glint = np.maximum(0.0, alignment) * glint_strength
        glint = ndi.gaussian_filter(glint, sigma=3.0)

        sea = np.where(~sky_mask, sea + glint, sea)

    # --- Composite with horizon blend ---
    blend_width = max(1, int(height * 0.03))
    result = np.zeros((height, width), dtype=np.float64)

    # Above horizon
    result[:horizon_px - blend_width, :] = sky[:horizon_px - blend_width, :]

    # Horizon blend zone
    for i in range(max(0, horizon_px - blend_width),
                   min(height, horizon_px + blend_width)):
        t = (i - (horizon_px - blend_width)) / (2 * blend_width)
        t = np.clip(t, 0.0, 1.0)
        result[i, :] = (1.0 - t) * sky[i, :] + t * sea[i, :]

    # Below horizon
    result[horizon_px + blend_width:, :] = sea[horizon_px + blend_width:, :]

    # --- Horizon haze ---
    haze_intensity = 0.12 + 0.04 * sea_state
    for i in range(height):
        dist = abs(i - horizon_px) / (height * 0.06)
        haze = np.exp(-dist**2) * haze_intensity
        result[i, :] = result[i, :] * (1.0 - haze) + 0.5 * haze

    return np.clip(result, 0.0, 1.0)


def add_simple_clouds(
    image: np.ndarray,
    cloud_cover: float = 0.2,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Optionally add cloud-like patterns to the sky region.

    Args:
        image: (H, W) grayscale float64 in [0, 1].
        cloud_cover: Fraction of sky covered [0, 1].
        seed: Random seed.

    Returns:
        (H, W) image with clouds.
    """
    if cloud_cover <= 0:
        return image.copy()

    h, w = image.shape
    horizon = int(h * 0.35)
    if horizon <= 0:
        return image.copy()

    cloud = _generate_wave_spectrum(
        (horizon, w), wind_speed_ms=5.0,
        wave_direction_deg=0.0, seed=seed,
    )
    cloud = ndi.gaussian_filter(cloud, sigma=8.0, mode='reflect')
    cmin, cmax = cloud.min(), cloud.max()
    cloud = (cloud - cmin) / (cmax - cmin + 1e-10)

    threshold = 1.0 - cloud_cover
    cloud_mask = cloud > threshold
    cloud_bright = (cloud - threshold) / (1.0 - threshold + 1e-10) * 0.25

    result = image.copy()
    result[:horizon, :] += cloud_bright * cloud_mask
    return np.clip(result, 0.0, 1.0)
