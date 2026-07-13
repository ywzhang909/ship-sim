"""Sensor degradation effects: MTF and noise.

Implements:
1. Sensor MTF (Gaussian approximation for optics + detector)
2. Gaussian read noise
3. Shot noise (Poisson)
4. Quantization noise

Based on Section 8 of the technical report.
"""

import math

import numpy as np
from scipy import ndimage as ndi


def apply_mtf_blur(
    image: np.ndarray,
    pixel_pitch_um: float = 10.0,
    focal_length_mm: float = 100.0,
    aperture_mm: float = 50.0,
) -> np.ndarray:
    """Apply sensor MTF blur approximated as Gaussian.

    The total MTF is the product of optics and detector MTFs.
    We approximate the combined effect as a Gaussian blur.

    Args:
        image: (H, W) grayscale float64 in [0, 1].
        pixel_pitch_um: Detector pixel pitch in micrometers.
        focal_length_mm: Optics focal length in mm.
        aperture_mm: Optics aperture diameter in mm.

    Returns:
        (H, W) MTF-blurred image.
    """
    # Diffraction-limited optics: Airy disk radius ~ 1.22 * λ * f/D
    # For mid-wave IR (4μm) with typical f/D:
    wavelength_um = 4.0  # μm (mid-wave IR)
    f_number = focal_length_mm / max(aperture_mm, 1.0)

    # Diffraction-limited spot diameter in μm
    airy_diameter_um = 2.44 * wavelength_um * f_number

    # Convert to pixels
    sigma_pixels = airy_diameter_um / (2 * pixel_pitch_um * 2.355)  # FWHM -> sigma

    # Detector MTF: sinc function, approximated as Gaussian
    detector_sigma = 0.5  # half pixel

    # Combined sigma
    combined_sigma = math.sqrt(sigma_pixels**2 + detector_sigma**2)
    combined_sigma = max(combined_sigma, 0.3)

    if combined_sigma < 0.4:
        return image.copy()

    return ndi.gaussian_filter(image, sigma=combined_sigma, mode='reflect')


def add_sensor_noise(
    image: np.ndarray,
    noise_level: float = 0.02,
    shot_noise_scale: float = 0.01,
) -> np.ndarray:
    """Add sensor noise (Gaussian read noise + Poisson shot noise).

    Args:
        image: (H, W) grayscale float64 in [0, 1].
        noise_level: Standard deviation of Gaussian read noise.
        shot_noise_scale: Scale factor for Poisson shot noise.

    Returns:
        (H, W) noisy image in [0, 1].
    """
    rng = np.random.RandomState(42)

    # Gaussian read noise
    gaussian_noise = rng.randn(*image.shape) * noise_level

    # Poisson shot noise
    # For a pixel value I, shot noise std = sqrt(I * scale)
    shot_variance = image * shot_noise_scale
    shot_noise = rng.randn(*image.shape) * np.sqrt(np.maximum(shot_variance, 1e-10))

    total_noise = gaussian_noise + shot_noise
    noisy = image + total_noise

    # Quantization noise (8-bit): Δ / √12
    quantization_step = 1.0 / 256.0
    quant_noise = rng.uniform(-0.5, 0.5, image.shape) * quantization_step / math.sqrt(12)
    noisy = noisy + quant_noise

    return np.clip(noisy, 0.0, 1.0)


def apply_sensor_effects(
    image: np.ndarray,
    pixel_pitch_um: float = 10.0,
    focal_length_mm: float = 100.0,
    noise_level: float = 0.02,
) -> np.ndarray:
    """Apply full sensor degradation: MTF blur + noise.

    Args:
        image: (H, W) grayscale float64 in [0, 1].
        pixel_pitch_um: Pixel pitch in μm.
        focal_length_mm: Focal length in mm.
        noise_level: Relative noise level.

    Returns:
        (H, W) sensor-degraded image in [0, 1].
    """
    # MTF blur
    blurred = apply_mtf_blur(image, pixel_pitch_um, focal_length_mm)

    # Noise
    noisy = add_sensor_noise(blurred, noise_level=noise_level)

    return noisy
