"""Optimization loop for Neural Style Transfer (L-BFGS and Adam)."""

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Dict, List, Tuple

from PIL import Image
import torch

from .config import NSTConfig
from .data_pipeline import (
    build_initial_canvas,
    get_normalized_bounds,
    load_image_pair,
    tensor_to_pil,
)
from .losses import NSTLossBundle
from .vgg_extractor import VGG19FeatureExtractor


@dataclass
class OptimizationHistory:
    """Stores per-step optimization loss metrics and elapsed runtime."""

    steps: List[int] = field(default_factory=list)
    total_loss: List[float] = field(default_factory=list)
    content_loss: List[float] = field(default_factory=list)
    style_loss: List[float] = field(default_factory=list)
    tv_loss: List[float] = field(default_factory=list)
    raw_content_loss: List[float] = field(default_factory=list)
    raw_style_loss: List[float] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def record(self, step: int, metrics: Dict[str, float]) -> None:
        """Append metrics for a completed optimization step."""
        self.steps.append(step)
        self.total_loss.append(metrics["total"])
        self.content_loss.append(metrics["content"])
        self.style_loss.append(metrics["style"])
        self.tv_loss.append(metrics["tv"])
        self.raw_content_loss.append(metrics["raw_content"])
        self.raw_style_loss.append(metrics["raw_style"])


@dataclass
class OptimizationResult:
    """Outputs produced by a complete NST optimization run."""

    config: NSTConfig
    content_pil: Image.Image
    style_pil: Image.Image
    final_pil: Image.Image
    snapshots: List[Tuple[int, Image.Image]]
    history: OptimizationHistory
    device_used: str


def resolve_device(device_pref: str) -> torch.device:
    """Select CUDA if available when device_pref == 'auto', otherwise use requested device."""
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def run_style_transfer(config: NSTConfig, verbose: bool = True) -> OptimizationResult:
    """Execute the end-to-end Neural Style Transfer optimization pipeline."""
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)

    output_dir = Path(config.output_dir)
    snapshots_dir = output_dir / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    content_tensor, style_tensor, content_pil, style_pil = load_image_pair(
        content_path=config.content_path,
        style_path=config.style_path,
        device=device,
        max_size=config.max_image_size,
        match_style_to_content=config.match_style_to_content,
    )

    all_layers = tuple(dict.fromkeys([*config.content_layers, *config.resolve_style_layers()]))
    extractor = VGG19FeatureExtractor(
        target_layers=all_layers,
        pooling=config.pooling,
        pretrained=True,
    ).to(device)

    with torch.no_grad():
        content_features = extractor(content_tensor)
        style_features = extractor(style_tensor)

    loss_bundle = NSTLossBundle(
        content_targets=content_features,
        style_targets=style_features,
        content_layers=config.content_layers,
        style_layer_weights=config.style_layer_weights,
        content_weight=config.content_weight,
        style_weight=config.style_weight,
        tv_weight=config.tv_weight,
    )

    canvas = build_initial_canvas(
        content_tensor=content_tensor,
        init_method=config.init_method,
        noise_blend=config.init_noise_blend,
        seed=config.seed,
    )
    lower_bound, upper_bound = get_normalized_bounds(device)

    if config.optimizer == "lbfgs":
        optimizer: torch.optim.Optimizer = torch.optim.LBFGS(
            [canvas], lr=config.lbfgs_lr, max_iter=1
        )
    elif config.optimizer == "adam":
        optimizer = torch.optim.Adam([canvas], lr=config.learning_rate)
    else:
        raise ValueError(f"Unsupported optimizer: {config.optimizer!r}")

    history = OptimizationHistory()
    snapshots: List[Tuple[int, Image.Image]] = [(0, tensor_to_pil(canvas))]
    snapshots[0][1].save(snapshots_dir / "step_0000.png")

    if verbose:
        print(
            f"[NST] Device={device} | Optimizer={config.optimizer.upper()} | "
            f"ContentShape={tuple(content_tensor.shape)} | StyleShape={tuple(style_tensor.shape)}"
        )

    start_time = time.perf_counter()

    for step in range(1, config.num_steps + 1):
        latest_metrics: Dict[str, float] = {}

        if config.optimizer == "lbfgs":
            def closure() -> torch.Tensor:
                optimizer.zero_grad()
                canvas_features = extractor(canvas)
                loss, metrics = loss_bundle(canvas_features, canvas)
                loss.backward()
                latest_metrics.update(metrics)
                return loss

            optimizer.step(closure)
        else:
            optimizer.zero_grad()
            canvas_features = extractor(canvas)
            loss, latest_metrics = loss_bundle(canvas_features, canvas)
            loss.backward()
            optimizer.step()

        # Project canvas back into valid ImageNet-normalized [0, 1] RGB range
        with torch.no_grad():
            canvas.clamp_(lower_bound, upper_bound)

        history.record(step, latest_metrics)

        if config.snapshot_interval > 0 and step % config.snapshot_interval == 0:
            snap_img = tensor_to_pil(canvas)
            snap_img.save(snapshots_dir / f"step_{step:04d}.png")
            snapshots.append((step, snap_img))

        if verbose and (step == 1 or step % config.log_interval == 0 or step == config.num_steps):
            print(
                f"Step {step:4d}/{config.num_steps} | "
                f"Total={latest_metrics['total']:.4e} | "
                f"Content={latest_metrics['content']:.4e} | "
                f"Style={latest_metrics['style']:.4e} | "
                f"TV={latest_metrics['tv']:.4e}"
            )

    history.elapsed_seconds = time.perf_counter() - start_time

    final_pil = tensor_to_pil(canvas)
    final_path = output_dir / "stylized_final.png"
    final_pil.save(final_path)

    if not snapshots or snapshots[-1][0] != config.num_steps:
        snapshots.append((config.num_steps, final_pil))

    return OptimizationResult(
        config=config,
        content_pil=content_pil,
        style_pil=style_pil,
        final_pil=final_pil,
        snapshots=snapshots,
        history=history,
        device_used=str(device),
    )
