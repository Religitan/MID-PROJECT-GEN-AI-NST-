"""CLI entrypoint for Neural Style Transfer (NST) from scratch."""

import argparse
import json
from pathlib import Path
from typing import List, Tuple

from src.config import NSTConfig
from src.nst_optimizer import OptimizationResult, run_style_transfer
from src.visualization import (
    plot_ablation_grid,
    plot_comparison_grid,
    plot_loss_curves,
    plot_progression_strip,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for single NST run or hyperparameter experiments."""
    parser = argparse.ArgumentParser(
        description="Neural Style Transfer (NST) using VGG-19 middle-layer Gram Matrix optimization."
    )
    parser.add_argument("--content", type=Path, default=Path("Gambar/Content.jpeg"))
    parser.add_argument("--style", type=Path, default=Path("Gambar/Style.jpeg"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/default_run"))
    parser.add_argument("--max-size", type=int, default=512)
    parser.add_argument("--optimizer", choices=["lbfgs", "adam"], default="lbfgs")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.05, help="Learning rate for Adam optimizer.")
    parser.add_argument("--content-weight", type=float, default=1.0)
    parser.add_argument("--style-weight", type=float, default=1e6)
    parser.add_argument("--tv-weight", type=float, default=0.25)
    parser.add_argument("--pooling", choices=["avg", "max"], default="avg")
    parser.add_argument("--init-method", choices=["content", "random", "blend"], default="content")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--run-experiments",
        action="store_true",
        help="Run a hyperparameter comparison suite (style weight & optimizer ablation).",
    )
    return parser.parse_args()


def save_run_artifacts(result: OptimizationResult, title_prefix: str = "VGG-19 NST") -> None:
    """Generate and save loss plots, visual comparison, progression strip, and JSON metrics."""
    out_dir = Path(result.config.output_dir)
    plot_loss_curves(
        result.history,
        out_dir / "loss_curves.png",
        title=f"{title_prefix} ({result.config.optimizer.upper()}, style_w={result.config.style_weight:.0e})",
    )
    plot_comparison_grid(
        result,
        out_dir / "comparison_grid.png",
        title=f"{title_prefix}: Content vs Style vs Stylized Result",
    )
    plot_progression_strip(result.snapshots, out_dir / "progression_strip.png")

    summary = {
        "device": result.device_used,
        "optimizer": result.config.optimizer,
        "num_steps": result.config.num_steps,
        "max_image_size": result.config.max_image_size,
        "pooling": result.config.pooling,
        "content_layers": list(result.config.content_layers),
        "style_layer_weights": result.config.style_layer_weights,
        "content_weight": result.config.content_weight,
        "style_weight": result.config.style_weight,
        "tv_weight": result.config.tv_weight,
        "elapsed_seconds": round(result.history.elapsed_seconds, 3),
        "initial_total_loss": result.history.total_loss[0],
        "final_total_loss": result.history.total_loss[-1],
        "final_content_loss": result.history.content_loss[-1],
        "final_style_loss": result.history.style_loss[-1],
        "final_tv_loss": result.history.tv_loss[-1],
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_hyperparameter_experiments(args: argparse.Namespace) -> None:
    """Run controlled experiments comparing style weights and optimizers (L-BFGS vs Adam)."""
    exp_root = Path("outputs/experiments")
    configs: List[Tuple[str, NSTConfig]] = [
        (
            "L-BFGS | Style=1e5 (Subtle)",
            NSTConfig(
                content_path=args.content,
                style_path=args.style,
                output_dir=exp_root / "exp1_lbfgs_style_1e5",
                max_image_size=args.max_size,
                optimizer="lbfgs",
                num_steps=150,
                content_weight=1.0,
                style_weight=1e5,
                tv_weight=args.tv_weight,
                pooling=args.pooling,
                device=args.device,
            ),
        ),
        (
            "L-BFGS | Style=1e6 (Balanced)",
            NSTConfig(
                content_path=args.content,
                style_path=args.style,
                output_dir=exp_root / "exp2_lbfgs_style_1e6",
                max_image_size=args.max_size,
                optimizer="lbfgs",
                num_steps=150,
                content_weight=1.0,
                style_weight=1e6,
                tv_weight=args.tv_weight,
                pooling=args.pooling,
                device=args.device,
            ),
        ),
        (
            "L-BFGS | Style=5e6 (Strong)",
            NSTConfig(
                content_path=args.content,
                style_path=args.style,
                output_dir=exp_root / "exp3_lbfgs_style_5e6",
                max_image_size=args.max_size,
                optimizer="lbfgs",
                num_steps=150,
                content_weight=1.0,
                style_weight=5e6,
                tv_weight=args.tv_weight,
                pooling=args.pooling,
                device=args.device,
            ),
        ),
        (
            "Adam (lr=0.05) | Style=1e6",
            NSTConfig(
                content_path=args.content,
                style_path=args.style,
                output_dir=exp_root / "exp4_adam_style_1e6",
                max_image_size=args.max_size,
                optimizer="adam",
                learning_rate=0.05,
                num_steps=150,
                content_weight=1.0,
                style_weight=1e6,
                tv_weight=args.tv_weight,
                pooling=args.pooling,
                device=args.device,
            ),
        ),
    ]

    results: List[Tuple[str, OptimizationResult]] = []
    for label, cfg in configs:
        print(f"\n=== Running Experiment: {label} ===")
        res = run_style_transfer(cfg, verbose=True)
        save_run_artifacts(res, title_prefix=label)
        results.append((label, res))

    plot_ablation_grid(
        results,
        exp_root / "ablation_comparison.png",
        title="Hyperparameter Tuning & Optimizer Comparison (VGG-19 Gram Matrix NST)",
    )
    print(f"\nAll experiments finished. Summary grid saved to: {exp_root / 'ablation_comparison.png'}")


def main() -> None:
    args = parse_args()
    if args.run_experiments:
        run_hyperparameter_experiments(args)
        return

    cfg = NSTConfig(
        content_path=args.content,
        style_path=args.style,
        output_dir=args.output_dir,
        max_image_size=args.max_size,
        optimizer=args.optimizer,
        num_steps=args.steps,
        learning_rate=args.lr,
        content_weight=args.content_weight,
        style_weight=args.style_weight,
        tv_weight=args.tv_weight,
        pooling=args.pooling,
        init_method=args.init_method,
        device=args.device,
    )
    result = run_style_transfer(cfg, verbose=True)
    save_run_artifacts(result)
    print(f"\nFinished in {result.history.elapsed_seconds:.2f}s. Outputs saved to: {cfg.output_dir}")


if __name__ == "__main__":
    main()
