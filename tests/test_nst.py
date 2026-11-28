"""Unit tests verifying VGG-19 NST data pipeline, Gram Matrix math, and gradient flow."""

from pathlib import Path
import sys

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import build_initial_canvas, load_image_pair, tensor_to_pil
from src.losses import NSTLossBundle, compute_gram_matrix, total_variation_loss
from src.vgg_extractor import VGG19FeatureExtractor


def test_gram_matrix_symmetry_and_shape() -> None:
    """Gram matrix must have shape (B, C, C), be symmetric, and be positive semi-definite."""
    features = torch.randn(2, 16, 8, 8)
    gram = compute_gram_matrix(features, normalize=True)

    assert gram.shape == (2, 16, 16)
    assert torch.allclose(gram, gram.transpose(1, 2), atol=1e-6)

    eigenvalues = torch.linalg.eigvalsh(gram[0])
    assert torch.all(eigenvalues >= -1e-5)


def test_gram_matrix_spatial_invariance_scale() -> None:
    """Normalized Gram matrix of a constant feature map should stay independent of spatial size."""
    small = torch.ones(1, 4, 8, 8) * 2.0
    large = torch.ones(1, 4, 32, 32) * 2.0

    gram_small = compute_gram_matrix(small, normalize=True)
    gram_large = compute_gram_matrix(large, normalize=True)
    assert torch.allclose(gram_small, gram_large, atol=1e-6)


def test_vgg_extractor_frozen_and_named_layers() -> None:
    """VGG-19 weights must stay frozen while gradients flow back to the input canvas."""
    extractor = VGG19FeatureExtractor(
        target_layers=("conv1_1", "conv4_1", "conv4_2"),
        pooling="avg",
        pretrained=False,
    )

    for param in extractor.parameters():
        assert param.requires_grad is False

    x = torch.randn(1, 3, 64, 64, requires_grad=True)
    feats = extractor(x)
    assert set(feats.keys()) == {"conv1_1", "conv4_1", "conv4_2"}

    loss = feats["conv4_2"].sum()
    loss.backward()

    assert x.grad is not None
    assert x.grad.abs().sum().item() > 0.0
    for param in extractor.parameters():
        assert param.grad is None


def test_loss_bundle_zero_when_canvas_matches_both_targets() -> None:
    """Content and Style losses must be zero when canvas equals both content and style."""
    extractor = VGG19FeatureExtractor(
        target_layers=("conv1_1", "conv4_2"),
        pooling="avg",
        pretrained=False,
    )
    img = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        targets = extractor(img)

    bundle = NSTLossBundle(
        content_targets=targets,
        style_targets=targets,
        content_layers=("conv4_2",),
        style_layer_weights={"conv1_1": 1.0},
        content_weight=1.0,
        style_weight=1e5,
        tv_weight=0.0,
    )

    canvas = img.clone().requires_grad_(True)
    canvas_feats = extractor(canvas)
    total_loss, metrics = bundle(canvas_feats, canvas)

    assert metrics["content"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["style"] == pytest.approx(0.0, abs=1e-7)
    assert total_loss.item() == pytest.approx(0.0, abs=1e-7)


def test_total_variation_zero_on_constant_image() -> None:
    """TV loss of a spatially uniform image must be zero."""
    constant = torch.ones(1, 3, 32, 32)
    assert total_variation_loss(constant).item() == pytest.approx(0.0, abs=1e-7)


def test_data_pipeline_roundtrip_on_sample_images() -> None:
    """Verify loading Gambar/Content.jpeg and Gambar/Style.jpeg and roundtripping to PIL."""
    content_path = PROJECT_ROOT / "Gambar" / "Content.jpeg"
    style_path = PROJECT_ROOT / "Gambar" / "Style.jpeg"
    if not content_path.exists() or not style_path.exists():
        pytest.skip("Sample images not present in Gambar/")

    device = torch.device("cpu")
    content_t, style_t, content_pil, style_pil = load_image_pair(
        content_path, style_path, device=device, max_size=256
    )

    assert content_t.ndim == 4 and content_t.shape[0] == 1 and content_t.shape[1] == 3
    assert style_t.ndim == 4 and style_t.shape[0] == 1 and style_t.shape[1] == 3
    assert max(content_pil.size) <= 256
    assert max(style_pil.size) <= 256

    canvas = build_initial_canvas(content_t, init_method="content")
    assert canvas.requires_grad is True

    reconstructed = tensor_to_pil(canvas)
    assert reconstructed.size == content_pil.size
