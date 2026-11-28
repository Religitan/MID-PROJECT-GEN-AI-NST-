"""Loss functions for Neural Style Transfer: Content Loss, Gram Matrix Style Loss, and TV Loss."""

from typing import Dict, Mapping, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_gram_matrix(feature_map: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Compute the Gram Matrix of a 4D convolutional feature map.

    Given feature map F of shape (B, C, H, W), reshape to (B, C, N) where N = H * W,
    and compute G = F @ F^T of shape (B, C, C). G captures channel-wise feature correlations
    (texture/style statistics) independent of spatial arrangement.

    Args:
        feature_map: Tensor of shape (B, C, H, W).
        normalize: If True, divide by (C * H * W) so layer scales remain balanced.

    Returns:
        Gram matrix tensor of shape (B, C, C).
    """
    if feature_map.ndim != 4:
        raise ValueError(f"Expected 4D feature map (B, C, H, W), got shape {tuple(feature_map.shape)}")

    batch_size, channels, height, width = feature_map.shape
    num_elements = height * width
    flattened = feature_map.view(batch_size, channels, num_elements)
    gram = torch.bmm(flattened, flattened.transpose(1, 2))

    if normalize:
        gram = gram / float(channels * num_elements)

    return gram


def total_variation_loss(image: torch.Tensor) -> torch.Tensor:
    """Compute resolution-invariant L1 Total Variation loss to suppress high-frequency noise."""
    if image.ndim != 4:
        raise ValueError(f"Expected 4D image tensor (B, C, H, W), got shape {tuple(image.shape)}")
    diff_h = torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :]).mean()
    diff_w = torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1]).mean()
    return diff_h + diff_w


class NSTLossBundle(nn.Module):
    """Combines Content Loss, multi-layer Gram Matrix Style Loss, and Total Variation Loss."""

    def __init__(
        self,
        content_targets: Mapping[str, torch.Tensor],
        style_targets: Mapping[str, torch.Tensor],
        content_layers: Sequence[str],
        style_layer_weights: Mapping[str, float],
        content_weight: float = 1.0,
        style_weight: float = 1e6,
        tv_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.content_layers = tuple(content_layers)
        self.style_layer_weights = dict(style_layer_weights)
        self.content_weight = float(content_weight)
        self.style_weight = float(style_weight)
        self.tv_weight = float(tv_weight)

        # Store detached reference targets so gradients never flow back into reference tensors
        self.content_targets: Dict[str, torch.Tensor] = {
            layer: content_targets[layer].detach() for layer in self.content_layers
        }
        self.style_gram_targets: Dict[str, torch.Tensor] = {
            layer: compute_gram_matrix(style_targets[layer].detach(), normalize=True)
            for layer in self.style_layer_weights
        }

    def forward(
        self,
        canvas_features: Mapping[str, torch.Tensor],
        canvas_image: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute weighted total loss and scalar breakdown metrics."""
        device = canvas_image.device

        content_loss = torch.zeros((), device=device, dtype=torch.float32)
        for layer in self.content_layers:
            content_loss = content_loss + F.mse_loss(
                canvas_features[layer], self.content_targets[layer]
            )
        if self.content_layers:
            content_loss = content_loss / float(len(self.content_layers))

        style_loss = torch.zeros((), device=device, dtype=torch.float32)
        total_style_layer_weight = sum(self.style_layer_weights.values()) or 1.0
        for layer, layer_weight in self.style_layer_weights.items():
            canvas_gram = compute_gram_matrix(canvas_features[layer], normalize=True)
            layer_mse = F.mse_loss(canvas_gram, self.style_gram_targets[layer])
            style_loss = style_loss + (layer_weight / total_style_layer_weight) * layer_mse

        tv_loss = total_variation_loss(canvas_image) if self.tv_weight > 0 else torch.zeros((), device=device)

        weighted_content = self.content_weight * content_loss
        weighted_style = self.style_weight * style_loss
        weighted_tv = self.tv_weight * tv_loss
        total_loss = weighted_content + weighted_style + weighted_tv

        metrics = {
            "total": float(total_loss.detach().item()),
            "content": float(weighted_content.detach().item()),
            "style": float(weighted_style.detach().item()),
            "tv": float(weighted_tv.detach().item()),
            "raw_content": float(content_loss.detach().item()),
            "raw_style": float(style_loss.detach().item()),
        }
        return total_loss, metrics
