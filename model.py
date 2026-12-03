"""Full RGB HEM-Path architecture and TensorFlow-compatible weight loading."""

from zipfile import BadZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def conv(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, 3, padding=0)


def apply(layer, image, activation=True):
    output = layer(F.pad(image, (1, 1, 1, 1), mode="reflect"))
    return F.leaky_relu(output, 0.2) if activation else output


class HEMPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.ModuleList([conv(width, 16) for width in (3, 16, 32, 48, 64)])
        self.scale = nn.ModuleList([conv(a, b) for a, b in (
            (3, 16), (16, 32), (32, 64), (64, 128), (128, 128),
            (256, 64), (128, 32), (64, 16), (32, 16),
        )])
        self.decoder = nn.ModuleList([conv(a, b) for a, b in (
            (96, 80), (80, 64), (64, 32), (32, 16), (16, 3),
        )])

    def encode(self, image):
        dense = apply(self.dense[0], image)
        for layer in self.dense[1:]:
            dense = torch.cat((apply(layer, dense), dense), dim=1)

        skips = [apply(self.scale[0], image)]
        for layer in self.scale[1:5]:
            skips.append(apply(layer, F.max_pool2d(skips[-1], 2)))
        scaled = skips[-1]
        for layer, skip in zip(self.scale[5:], reversed(skips[:-1])):
            upsampled = F.interpolate(scaled, scale_factor=2, mode="nearest")
            scaled = apply(layer, torch.cat((upsampled, skip), dim=1))
        return torch.cat((dense, scaled), dim=1)

    def decode(self, features):
        for layer in self.decoder[:-1]:
            features = apply(layer, features)
        return torch.tanh(apply(self.decoder[-1], features, activation=False))

    def load_weights(self, path):
        layers = [(layer, f"Encoder/encoder/conv1_{i}")
                  for i, layer in enumerate(self.dense, 1)]
        scopes = [f"conv1_{i}" for i in range(1, 6)] + [f"conv2_{i}" for i in range(1, 5)]
        layers += [(layer, f"Scale/Scale/{scope}") for layer, scope in zip(self.scale, scopes)]
        layers += [(layer, f"Decoder/decoder/conv2_{i}")
                   for i, layer in enumerate(self.decoder, 1)]
        try:
            with np.load(path, allow_pickle=False) as weights, torch.no_grad():
                for layer, key in layers:
                    kernel = weights[f"{key}/kernel"].transpose(3, 2, 0, 1)
                    bias = weights[f"{key}/bias"]
                    if kernel.shape != tuple(layer.weight.shape) or bias.shape != tuple(layer.bias.shape):
                        raise ValueError(f"Unexpected tensor shape for {key}")
                    if not np.isfinite(kernel).all() or not np.isfinite(bias).all():
                        raise ValueError(f"Non-finite checkpoint values for {key}")
                    layer.weight.copy_(torch.from_numpy(kernel))
                    layer.bias.copy_(torch.from_numpy(bias))
        except (BadZipFile, KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid HEM-Path NPZ checkpoint: {path} ({exc})") from exc


def fuse_features(he, mpm):
    def activity(features):
        l1 = features.abs().sum(dim=1, keepdim=True)
        l2 = features.square().sum(dim=1, keepdim=True).sqrt()
        return 0.5 * (l1 + l2)

    he_strength, mpm_strength = activity(he), activity(mpm)
    total = he_strength + mpm_strength
    total = total.masked_fill(total == 0, 1)
    return (he_strength / total) * he + (mpm_strength / total) * mpm
