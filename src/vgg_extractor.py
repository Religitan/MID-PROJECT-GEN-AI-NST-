"""VGG-19 intermediate feature extractor with frozen weights for Neural Style Transfer."""

from typing import Dict, Iterable, Literal, OrderedDict as OrderedDictType
from collections import OrderedDict

import torch
import torch.nn as nn
from torchvision.models import VGG19_Weights, vgg19


class VGG19FeatureExtractor(nn.Module):
    """Extracts intermediate convolutional activations from a frozen pretrained VGG-19.

    Layers are dynamically named following the standard VGG-19 convention
    (e.g., ``conv1_1``, ``conv2_1``, ``conv3_1``, ``conv4_1``, ``conv4_2``, ``conv5_1``),
    without relying on fragile hardcoded integer indices.
    """

    def __init__(
        self,
        target_layers: Iterable[str],
        pooling: Literal["avg", "max"] = "avg",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.target_layers = tuple(dict.fromkeys(target_layers))
        if not self.target_layers:
            raise ValueError("target_layers must contain at least one layer name.")

        weights = VGG19_Weights.DEFAULT if pretrained else None
        raw_features = vgg19(weights=weights).features

        named_layers: OrderedDictType[str, nn.Module] = OrderedDict()
        block_idx = 1
        conv_idx = 0
        remaining_targets = set(self.target_layers)

        for layer in raw_features.children():
            if isinstance(layer, nn.Conv2d):
                conv_idx += 1
                name = f"conv{block_idx}_{conv_idx}"
                named_layers[name] = layer
            elif isinstance(layer, nn.ReLU):
                name = f"relu{block_idx}_{conv_idx}"
                # Out-of-place ReLU is required so autograd preserves intermediate tensors
                named_layers[name] = nn.ReLU(inplace=False)
            elif isinstance(layer, nn.MaxPool2d):
                name = f"pool{block_idx}"
                if pooling == "avg":
                    named_layers[name] = nn.AvgPool2d(
                        kernel_size=layer.kernel_size,
                        stride=layer.stride,
                        padding=layer.padding,
                    )
                elif pooling == "max":
                    named_layers[name] = layer
                else:
                    raise ValueError(f"Unsupported pooling mode: {pooling!r}")
                block_idx += 1
                conv_idx = 0
            else:
                name = f"layer_{len(named_layers)}"
                named_layers[name] = layer

            if name in remaining_targets:
                remaining_targets.remove(name)
                if not remaining_targets:
                    # Truncate network right after the deepest required layer
                    break

        if remaining_targets:
            raise ValueError(
                f"Requested VGG-19 layers not found: {sorted(remaining_targets)}. "
                f"Available up to conv{block_idx}_{conv_idx}."
            )

        self.features = nn.Sequential(named_layers)

        # Freeze all VGG-19 parameters: NST optimizes the image, never the network weights
        for param in self.features.parameters():
            param.requires_grad_(False)
        self.features.eval()

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run forward pass and collect feature maps for the requested target_layers."""
        activations: Dict[str, torch.Tensor] = {}
        target_set = set(self.target_layers)
        current = x
        for name, layer in self.features.named_children():
            current = layer(current)
            if name in target_set:
                activations[name] = current
        return activations
