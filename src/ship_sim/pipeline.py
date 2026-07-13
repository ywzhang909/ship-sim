"""Full ship simulation pipeline orchestrator.

Ties together all modules and returns intermediate results
for step-by-step visualization in the Streamlit app.
"""

from dataclasses import dataclass, field
from typing import Optional
import time

import numpy as np

from ship_sim.config import SimulationParams
from ship_sim.segmentation import load_lab_photo, segment_ship
from ship_sim.view_angle import get_ship_at_angle, place_ship_on_canvas
from ship_sim.sea_background import generate_sea_surface, add_simple_clouds
from ship_sim.atmosphere import apply_atmospheric_transmission, apply_turbulence_blur
from ship_sim.motion_blur import apply_motion_blur
from ship_sim.sensor_noise import apply_sensor_effects


@dataclass
class PipelineResult:
    """Result of a full pipeline run with intermediate step outputs."""
    steps: dict[str, np.ndarray] = field(default_factory=dict)
    """Each step's output image keyed by step name."""
    descriptions: dict[str, str] = field(default_factory=dict)
    """Human-readable description for each step."""
    params: Optional[SimulationParams] = None
    """Parameters used for this run."""

    def add(self, name: str, description: str, image: np.ndarray):
        self.steps[name] = image
        self.descriptions[name] = description

    def get(self, name: str) -> Optional[np.ndarray]:
        return self.steps.get(name)

    def list_steps(self) -> list[str]:
        return list(self.steps.keys())


class ShipSimPipeline:
    """Orchestrates the full ship image simulation pipeline.

    Usage:
        pipeline = ShipSimPipeline()
        result = pipeline.run(params)
        # Access intermediate results:
        result.get("original_ship") / result.get("sea_background") / etc.
    """

    def __init__(self, dataset_threshold: Optional[float] = None):
        self.dataset_threshold = dataset_threshold

    def run(self, params: SimulationParams) -> PipelineResult:
        """Run the full pipeline with given parameters (single frame)."""
        result = PipelineResult(params=params)
        h, w = params.output_height, params.output_width

        angle = params.manual_angle_deg if params.manual_angle_deg is not None else params.azimuth_deg

        # ---- Step 1: Ship segmentation from lab photo ----
        ship, mask = get_ship_at_angle(params.azimuth_deg, manual_angle_override=params.manual_angle_deg)
        result.add(
            "original_ship",
            f"Ship extracted from lab photo at {angle:.0f}° angle. "
            f"Size: {ship.shape[1]}×{ship.shape[0]} px.",
            self._to_display(ship, mask),
        )

        sea = self._make_sea(params, h, w)
        result.add(
            "sea_background",
            f"Sea: state {params.sea_state}/6, wind {params.wind_speed_ms:.0f} m/s, "
            f"sun {params.sun_elevation_deg:.0f}°.",
            sea,
        )

        return self._run_post_ship(params, ship, mask, sea, params.x_offset, result)

    def _make_sea(self, params: SimulationParams, h: int, w: int) -> np.ndarray:
        wave_dir = params.azimuth_deg % 360
        sea = generate_sea_surface(
            height=h, width=w,
            wind_speed_ms=params.wind_speed_ms,
            sea_state=params.sea_state,
            sun_elevation_deg=params.sun_elevation_deg,
            wave_direction_deg=wave_dir,
        )
        cloud_cover = max(0.0, min(0.6, params.sea_state * 0.05 + 0.05))
        sea = add_simple_clouds(sea, cloud_cover=cloud_cover)
        return sea

    def _run_post_ship(
        self, params: SimulationParams, ship: np.ndarray, mask: np.ndarray,
        sea: np.ndarray, x_offset: float, result: PipelineResult,
    ) -> PipelineResult:
        """Run pipeline steps 2-9 using pre-computed ship and sea."""
        h, w = params.output_height, params.output_width

        # ---- Step 2: Scale and place ship on canvas ----
        ship_scale = params.ship_pixels_per_km
        base_scale = 0.35 * h / ship.shape[0]
        scale_factor = base_scale * ship_scale
        scale_factor = np.clip(scale_factor, 0.08, 1.5)
        horizon_y = 0.35 + 0.08 * np.clip((params.distance_km - 1.0) / 19.0, 0, 1)

        ship_placed, mask_placed = place_ship_on_canvas(
            ship, mask,
            canvas_width=w, canvas_height=h,
            horizon_y=horizon_y,
            ship_scale=scale_factor,
            x_offset=x_offset,
        )
        if "original_ship" not in result.list_steps():
            result.add(
                "ship_placed",
                f"Ship scaled (×{scale_factor:.2f}) at {params.distance_km:.1f} km. "
                f"Horizon at {horizon_y*100:.0f}%.",
                self._to_display(ship_placed, mask_placed),
            )

        # ---- Step 4: Composite ----
        composite = np.where(mask_placed > 0.5, ship_placed, sea)
        if "sea_background" not in result.list_steps():
            result.add("sea_background", "Background", sea)
        if "ship_placed" not in result.list_steps():
            result.add("ship_placed", "Ship placed", self._to_display(ship_placed, mask_placed))
        result.add("composite", "Ship composited onto sea.", composite)

        # ---- Step 5: Atmosphere ----
        hazed, haze_map = apply_atmospheric_transmission(
            composite, mask_placed,
            distance_km=params.distance_km,
            visibility_km=params.visibility_km,
        )
        tau = np.exp(-3.912 / params.visibility_km * params.distance_km)
        result.add(
            "atmosphere",
            f"Atmospheric transmission: τ = {tau:.3f}, haze {1-tau:.1%}.",
            hazed,
        )

        # ---- Step 6: Turbulence ----
        turbulent = apply_turbulence_blur(
            hazed, cn2=params.cn2,
            distance_km=params.distance_km,
            pixel_scale=1.0,
        )
        result.add(
            "turbulence",
            f"Turbulence: C_n² = {params.cn2:.0e}, σ ≈ {params.turbulence_psf_sigma:.1f} px.",
            turbulent,
        )

        # ---- Step 7: Motion blur ----
        motion_angle = (params.azimuth_deg + 90) % 360
        motion_len = params.motion_blur_length
        motion_img = apply_motion_blur(turbulent, blur_length=motion_len, angle_deg=motion_angle)
        result.add(
            "motion_blur",
            f"Motion blur: {params.ship_speed_knots:.0f} kn → {motion_len:.1f} px.",
            motion_img,
        )

        # ---- Step 8: Sensor noise ----
        sensor = apply_sensor_effects(
            motion_img,
            pixel_pitch_um=params.pixel_pitch_um,
            focal_length_mm=params.focal_length_mm,
            noise_level=params.sensor_noise_level,
        )
        result.add(
            "sensor_noise",
            f"Sensor: {params.focal_length_mm:.0f} mm, {params.pixel_pitch_um:.0f} μm, "
            f"noise σ={params.sensor_noise_level:.2%}.",
            sensor,
        )

        # ---- Step 9: Final ----
        final = np.clip(sensor * 255, 0, 255).astype(np.uint8)
        result.add("final", "Final simulated image.", final)

        return result

    def generate_sequence(self, params: SimulationParams) -> list[PipelineResult]:
        """Generate a sequence of frames with the ship moving.

        Returns list of PipelineResult objects, one per frame.
        The sea background is computed once and reused.
        """
        h, w = params.output_height, params.output_width

        angle = params.manual_angle_deg if params.manual_angle_deg is not None else params.azimuth_deg
        ship, mask = get_ship_at_angle(params.azimuth_deg, manual_angle_override=params.manual_angle_deg)
        sea = self._make_sea(params, h, w)

        results = []
        for i in range(params.num_frames):
            if params.sequence_mode == "横移":
                t = i / max(1, params.num_frames - 1)  # 0 → 1
                x_off = -0.8 + 1.6 * t  # sweep -0.8 to 0.8
            elif params.sequence_mode == "接近":
                t = i / max(1, params.num_frames - 1)
                # distance starts at ~90% of set value and goes to ~10%
                dist_factor = 0.9 - 0.8 * t
                params.distance_km = max(0.5, params.distance_km * dist_factor)
                x_off = 0.0
            else:
                x_off = 0.0

            frame_result = PipelineResult(params=params)
            frame_result.add(
                "original_ship",
                f"Frame {i+1}/{params.num_frames} — angle {angle:.0f}°.",
                self._to_display(ship, mask),
            )
            frame_result.add("sea_background", "Background", sea)
            self._run_post_ship(params, ship, mask, sea, x_off, frame_result)
            results.append(frame_result)

        return results

    @staticmethod
    def _to_display(ship: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Create a display-ready (H, W, 3) image from ship + mask.

        Shows ship on a transparent (dark) background for visualization.
        """
        if ship.ndim == 2:
            display = np.stack([ship, ship, ship], axis=-1)
        else:
            display = ship.copy()
        # Darken background to make ship visible
        bg_mask = ~mask
        if bg_mask.ndim == 2 and display.ndim == 3:
            for c in range(3):
                display[:, :, c] = np.where(bg_mask, display[:, :, c] * 0.15, display[:, :, c])
        return display
