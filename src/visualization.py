"""Visualization utilities for loss curves, visual comparisons, and ablation studies."""

from pathlib import Path
from typing import Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from .nst_optimizer import OptimizationHistory, OptimizationResult


def plot_loss_curves(
    history: OptimizationHistory,
    save_path: Path | str,
    title: str = "Neural Style Transfer Optimization Metrics",
) -> Path:
    """Plot Total, Content, Style, and TV loss curves across optimization steps."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    # Left panel: Weighted losses on log scale
    ax_log = axes[0]
    ax_log.plot(history.steps, history.total_loss, label="Total Loss", linewidth=2.2, color="#1f77b4")
    ax_log.plot(history.steps, history.content_loss, label="Weighted Content Loss", linewidth=1.8, color="#2ca02c")
    ax_log.plot(history.steps, history.style_loss, label="Weighted Style Loss", linewidth=1.8, color="#d62728")
    if any(v > 0 for v in history.tv_loss):
        ax_log.plot(history.steps, history.tv_loss, label="Weighted TV Loss", linewidth=1.4, linestyle="--", color="#9467bd")
    ax_log.set_yscale("log")
    ax_log.set_xlabel("Optimization Step")
    ax_log.set_ylabel("Loss (Log Scale)")
    ax_log.set_title("Weighted Loss Convergence")
    ax_log.grid(True, which="both", alpha=0.28)
    ax_log.legend(fontsize=8.5)

    # Right panel: Raw (unweighted) Content vs Style loss on twin axes
    ax_raw = axes[1]
    l1 = ax_raw.plot(
        history.steps, history.raw_content_loss, label="Raw Content MSE", color="#2ca02c", linewidth=1.8
    )
    ax_raw.set_xlabel("Optimization Step")
    ax_raw.set_ylabel("Raw Content MSE", color="#2ca02c")
    ax_raw.tick_params(axis="y", labelcolor="#2ca02c")
    ax_raw.grid(True, alpha=0.28)

    ax_raw2 = ax_raw.twinx()
    l2 = ax_raw2.plot(
        history.steps, history.raw_style_loss, label="Raw Style Gram MSE", color="#d62728", linewidth=1.8
    )
    ax_raw2.set_ylabel("Raw Style Gram MSE", color="#d62728")
    ax_raw2.tick_params(axis="y", labelcolor="#d62728")
    ax_raw2.set_yscale("log")

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax_raw.legend(lines, labels, loc="upper right", fontsize=8.5)
    ax_raw.set_title("Raw Content vs Style MSE Trade-off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_comparison_grid(
    result: OptimizationResult,
    save_path: Path | str,
    title: str | None = None,
) -> Path:
    """Save a 3-panel comparison figure: Content | Style | Stylized Result."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    panels = [
        (result.content_pil, f"Content Image ({result.content_pil.size[0]}x{result.content_pil.size[1]})"),
        (result.style_pil, f"Style Reference ({result.style_pil.size[0]}x{result.style_pil.size[1]})"),
        (
            result.final_pil,
            f"Stylized Output ({result.config.optimizer.upper()}, {result.config.num_steps} steps)",
        ),
    ]

    for ax, (img, label) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_progression_strip(
    snapshots: Sequence[Tuple[int, Image.Image]],
    save_path: Path | str,
    max_panels: int = 6,
) -> Path:
    """Render a horizontal strip showing optimization progression across steps."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if len(snapshots) > max_panels:
        indices = [round(i * (len(snapshots) - 1) / (max_panels - 1)) for i in range(max_panels)]
        selected = [snapshots[i] for i in indices]
    else:
        selected = list(snapshots)

    fig, axes = plt.subplots(1, len(selected), figsize=(3.2 * len(selected), 3.4), dpi=150)
    if len(selected) == 1:
        axes = [axes]

    for ax, (step, img) in zip(axes, selected):
        ax.imshow(img)
        ax.set_title(f"Step {step}", fontsize=9.5)
        ax.axis("off")

    fig.suptitle("Optimization Progression on Canvas Tensor", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_grid(
    entries: Sequence[Tuple[str, OptimizationResult]],
    save_path: Path | str,
    title: str = "Hyperparameter Tuning Comparison",
) -> Path:
    """Plot multiple hyperparameter experiment outputs side-by-side with loss curves."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(entries)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 7.2), dpi=150)
    if n == 1:
        axes = [[axes[0]], [axes[1]]]

    for idx, (label, res) in enumerate(entries):
        ax_img = axes[0][idx]
        ax_img.imshow(res.final_pil)
        ax_img.set_title(
            f"{label}\nTime: {res.history.elapsed_seconds:.1f}s | Final Loss: {res.history.total_loss[-1]:.2e}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_img.axis("off")

        ax_curve = axes[1][idx]
        ax_curve.plot(res.history.steps, res.history.total_loss, label="Total", color="#1f77b4")
        ax_curve.plot(res.history.steps, res.history.content_loss, label="Content", color="#2ca02c")
        ax_curve.plot(res.history.steps, res.history.style_loss, label="Style", color="#d62728")
        ax_curve.set_yscale("log")
        ax_curve.set_xlabel("Step")
        ax_curve.set_ylabel("Loss")
        ax_curve.grid(True, alpha=0.25)
        if idx == 0:
            ax_curve.legend(fontsize=8)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
