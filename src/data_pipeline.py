"""Data pipeline and image preprocessing utilities for Neural Style Transfer."""

from pathlib import Path
from typing import Literal, Tuple

from PIL import Image
import torch
from torchvision import transforms

# Standard ImageNet statistics expected by pretrained torchvision VGG-19
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_normalized_bounds(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return channel-wise (min, max) bounds in ImageNet-normalized tensor space."""
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    lower = (0.0 - mean) / std
    upper = (1.0 - mean) / std
    return lower, upper


def _compute_resized_hw(width: int, height: int, max_size: int) -> Tuple[int, int]:
    """Compute (new_height, new_width) preserving aspect ratio bounded by max_size."""
    if max_size <= 0:
        raise ValueError(f"max_size must be positive, got {max_size}.")
    scale = max_size / max(width, height)
    if scale >= 1.0:
        # Still ensure dimensions are even/reasonable; keep original size if <= max_size
        return height, width
    new_h = max(16, int(round(height * scale)))
    new_w = max(16, int(round(width * scale)))
    return new_h, new_w


def load_and_preprocess_image(
    image_path: Path | str,
    device: torch.device,
    max_size: int = 512,
    exact_hw: Tuple[int, int] | None = None,
) -> Tuple[torch.Tensor, Image.Image]:
    """Load an image as RGB, resize, normalize for VGG-19, and return (tensor, pil_resized).

    Args:
        image_path: Path to the input image file.
        device: Target PyTorch device.
        max_size: Maximum longer-side dimension when exact_hw is None.
        exact_hw: Optional explicit (height, width) resize target.

    Returns:
        Tuple of:
            - Normalized tensor with shape (1, 3, H, W) on `device`.
            - Resized PIL RGB image for visualization.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    pil_img = Image.open(path).convert("RGB")
    orig_w, orig_h = pil_img.size

    if exact_hw is not None:
        target_h, target_w = exact_hw
    else:
        target_h, target_w = _compute_resized_hw(orig_w, orig_h, max_size)

    resized_pil = pil_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    pipeline = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    tensor = pipeline(resized_pil).unsqueeze(0).to(device=device, dtype=torch.float32)

    if tensor.ndim != 4 or tensor.shape[1] != 3:
        raise RuntimeError(f"Expected (1, 3, H, W) tensor, got {tuple(tensor.shape)}")

    return tensor, resized_pil


def load_image_pair(
    content_path: Path | str,
    style_path: Path | str,
    device: torch.device,
    max_size: int = 512,
    match_style_to_content: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Image.Image, Image.Image]:
    """Load and validate both content and style images for NST.

    Returns:
        (content_tensor, style_tensor, content_pil, style_pil)
    """
    content_tensor, content_pil = load_and_preprocess_image(
        content_path, device=device, max_size=max_size
    )
    exact_hw = (content_tensor.shape[2], content_tensor.shape[3]) if match_style_to_content else None
    style_tensor, style_pil = load_and_preprocess_image(
        style_path, device=device, max_size=max_size, exact_hw=exact_hw
    )
    return content_tensor, style_tensor, content_pil, style_pil


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Denormalize a (1, 3, H, W) or (3, H, W) ImageNet-normalized tensor to a PIL RGB image."""
    if tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got {tensor.shape[0]}")
        img = tensor.squeeze(0)
    elif tensor.ndim == 3:
        img = tensor
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got {tensor.ndim}D")

    img = img.detach().cpu().float()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    denorm = (img * std + mean).clamp(0.0, 1.0)
    return transforms.ToPILImage()(denorm)


def build_initial_canvas(
    content_tensor: torch.Tensor,
    init_method: Literal["content", "random", "blend"] = "content",
    noise_blend: float = 0.15,
    seed: int = 42,
) -> torch.Tensor:
    """Create the optimizable target image tensor with requires_grad=True."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    lower, upper = get_normalized_bounds(content_tensor.device)

    if init_method == "content":
        canvas = content_tensor.clone().detach()
    elif init_method == "random":
        noise = torch.randn(content_tensor.shape, generator=generator, dtype=torch.float32)
        canvas = noise.to(content_tensor.device) * 0.5
        canvas = torch.clamp(canvas, lower, upper)
    elif init_method == "blend":
        noise = torch.randn(content_tensor.shape, generator=generator, dtype=torch.float32)
        noise = noise.to(content_tensor.device)
        canvas = (1.0 - noise_blend) * content_tensor.detach() + noise_blend * noise
        canvas = torch.clamp(canvas, lower, upper)
    else:
        raise ValueError(f"Unsupported init_method: {init_method!r}")

    return canvas.requires_grad_(True)
