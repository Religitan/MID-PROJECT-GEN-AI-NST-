"""Configuration dataclass and defaults for Neural Style Transfer."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Literal, Sequence


DEFAULT_STYLE_LAYER_WEIGHTS: Dict[str, float] = {
    "conv1_1": 1.0,
    "conv2_1": 0.8,
    "conv3_1": 0.5,
    "conv4_1": 0.3,
    "conv5_1": 0.1,
}


@dataclass
class NSTConfig:
    """Hyperparameters and paths for a Neural Style Transfer optimization run."""

    content_path: Path = Path("Gambar/Content.jpeg")
    style_path: Path = Path("Gambar/Style.jpeg")
    output_dir: Path = Path("outputs/default_run")

    # Preprocessing
    max_image_size: int = 512
    match_style_to_content: bool = False

    # Architecture & layer selection (middle-to-deep VGG-19 layers)
    pooling: Literal["avg", "max"] = "avg"
    content_layers: Sequence[str] = ("conv4_2",)
    style_layer_weights: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_STYLE_LAYER_WEIGHTS)
    )

    # Loss weights
    content_weight: float = 1.0
    style_weight: float = 1e6
    tv_weight: float = 0.25

    # Optimization (no network weights are trained; only the canvas tensor is optimized)
    optimizer: Literal["lbfgs", "adam"] = "lbfgs"
    num_steps: int = 300
    learning_rate: float = 0.05  # Used for Adam; L-BFGS defaults to 1.0 if not overridden
    lbfgs_lr: float = 1.0
    init_method: Literal["content", "random", "blend"] = "content"
    init_noise_blend: float = 0.15

    # Logging & reproducibility
    snapshot_interval: int = 50
    log_interval: int = 25
    seed: int = 42
    device: str = "auto"

    def resolve_style_layers(self) -> Sequence[str]:
        """Return the ordered list of style layer names."""
        return tuple(self.style_layer_weights.keys())
