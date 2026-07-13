"""Configuration and parameter definitions for the ship simulation pipeline."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SimulationParams:
    """All adjustable parameters for the ship image simulation pipeline."""

    # --- Ship parameters ---
    azimuth_deg: float = 90.0
    """View azimuth angle [0, 360]. 0=bow, 90=starboard, 180=stern."""
    distance_km: float = 5.0
    """Observer-to-ship distance in km [0.5, 20]."""
    ship_speed_knots: float = 10.0
    """Ship speed in knots [0, 30]."""

    # --- Source image override ---
    manual_angle_deg: Optional[int] = None
    """When set, uses this specific lab photo angle instead of azimuth_deg."""

    # --- Sequence parameters ---
    x_offset: float = 0.0
    """Horizontal canvas offset (-1 to 1, 0=center)."""
    num_frames: int = 10
    """Number of frames in sequence output."""
    sequence_mode: str = "横移"
    """'横移' (horizontal crossing) or '接近' (approaching)."""

    # --- Atmospheric parameters ---
    visibility_km: float = 15.0
    """Visibility in km [1, 50]."""
    cn2: float = 5e-14
    """Refractive index structure constant [1e-15, 1e-11]."""
    sun_elevation_deg: float = 45.0
    """Sun elevation [0, 90]."""

    # --- Sea parameters ---
    sea_state: int = 3
    """Beaufort sea state [0, 6]."""
    wind_speed_ms: float = 8.0
    """Wind speed at 10m [0, 20] m/s."""

    # --- Sensor parameters ---
    sensor_noise_level: float = 0.02
    """Read noise std [0, 0.1]."""
    focal_length_mm: float = 100.0
    """Focal length [50, 500] mm."""
    pixel_pitch_um: float = 10.0
    """Pixel pitch [5, 20] μm."""

    # --- Output ---
    output_width: int = 640
    """Output image width in px."""
    output_height: int = 512
    """Output image height in px."""

    # --- Derived properties ---
    @property
    def extinction_coeff(self) -> float:
        """Atmospheric extinction coefficient β (km⁻¹) from visibility.

        Uses Koschmieder's formula: β = 3.912 / visibility_km
        """
        if self.visibility_km <= 0:
            return 0.1
        return 3.912 / max(self.visibility_km, 0.1)

    @property
    def atmospheric_transmittance(self) -> float:
        """Beer-Lambert atmospheric transmittance at given distance."""
        return max(0.0, min(1.0, float(
            self._beer_lambert(self.distance_km, self.extinction_coeff)
        )))

    @property
    def ship_pixels_per_km(self) -> float:
        """Apparent ship pixel size scaling (pixels per km of distance).

        Higher focal length → larger ship. Higher distance → smaller ship.
        """
        # Reference: 100mm focal length, 5km distance gives ~1.0 scale
        scale = (self.focal_length_mm / 100.0) * (5.0 / max(self.distance_km, 0.5))
        return scale

    @property
    def motion_blur_length(self) -> float:
        """Motion blur kernel length in pixels.

        L = v_ship * t_int * cos(α) * f_sensor / R
        Simplified: blur_length ∝ speed / distance
        """
        # Reference: 10 knots at 5km → ~8 pixels blur
        blur = (self.ship_speed_knots / max(self.distance_km, 0.5)) * 4.0
        return max(0.0, blur)

    @property
    def turbulence_psf_sigma(self) -> float:
        """Turbulence PSF Gaussian sigma in pixels.

        Larger Cn2 and distance → more blur.
        """
        sigma = 0.5 + (self.cn2 / 1e-14) * (self.distance_km / 5.0) * 2.0
        return min(sigma, 20.0)  # cap at 20px

    @staticmethod
    def _beer_lambert(distance_km: float, beta: float) -> float:
        """Beer-Lambert law: transmittance = exp(-β * R)."""
        import math
        return math.exp(-beta * distance_km)


@dataclass
class PipelineStep:
    """Represents one step of the pipeline with its output image."""
    name: str
    title: str
    description: str
    image: Optional["np.ndarray"] = None  # type: ignore
    timestamp: float = 0.0
