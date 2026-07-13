"""Ship image simulation pipeline.

Embeds ship model photos into sea backgrounds with atmospheric effects,
turbulence, motion blur, and sensor noise for different distances, angles, and speeds.
"""

from ship_sim.config import SimulationParams, PipelineStep
from ship_sim.pipeline import ShipSimPipeline

__all__ = ["SimulationParams", "PipelineStep", "ShipSimPipeline"]
