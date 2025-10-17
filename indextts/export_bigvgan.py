#!/usr/bin/env python3
"""BigVGAN v2 ONNX exporter."""

import os
import importlib
import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from indextts.s2mel.modules.bigvgan import bigvgan
import indextts.s2mel.modules.bigvgan.activations as activations

ORT_RUNTIME = None
try:  # pragma: no cover - optional dependency
    ORT_RUNTIME = importlib.import_module("onnxruntime")
    ONNX_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover
    ONNX_AVAILABLE = False
    print("⚠️ onnxruntime not available. Install via `pip install onnxruntime`.")


warnings.filterwarnings("ignore", category=FutureWarning)


class _ONNXSnake(nn.Module):
    """ONNX friendly Snake activation."""

    def __init__(self, original):
        super().__init__()
        self.alpha_logscale = original.alpha_logscale
        self.no_div_by_zero = original.no_div_by_zero
        self.alpha = nn.Parameter(original.alpha.detach().clone())
        self.beta = None
        if hasattr(original, "beta"):
            self.beta = nn.Parameter(original.beta.detach().clone())

    def forward(self, x):
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = None
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
        if self.beta is not None:
            beta = self.beta.unsqueeze(0).unsqueeze(-1)
            if self.alpha_logscale:
                beta = torch.exp(beta)
        else:
            beta = alpha
        x = x + (1.0 / (beta + self.no_div_by_zero)) * torch.sin(x * alpha).pow(2)
        return x


class _ONNXLowPassFilter1d(nn.Module):
    def __init__(self, original, channels: int):
        super().__init__()
        self.pad_left = original.pad_left
        self.pad_right = original.pad_right
        self.padding_mode = original.padding_mode
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=original.filter.shape[-1],
            stride=original.stride,
            groups=channels,
            bias=False,
        )
        with torch.no_grad():
            self.conv.weight.copy_(original.filter.expand(channels, -1, -1))

    def forward(self, x):
        if self.pad_left > 0 or self.pad_right > 0:
            x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
        return self.conv(x)


class _ONNXUpSample1d(nn.Module):
    def __init__(self, original, channels: int):
        super().__init__()
        self.ratio = original.ratio
        self.pad = original.pad
        self.pad_left = original.pad_left
        self.pad_right = original.pad_right
        self.conv_transpose = nn.ConvTranspose1d(
            channels,
            channels,
            kernel_size=original.filter.shape[-1],
            stride=original.stride,
            groups=channels,
            bias=False,
        )
        with torch.no_grad():
            self.conv_transpose.weight.copy_(original.filter.expand(channels, -1, -1))

    def forward(self, x):
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * self.conv_transpose(x)
        if self.pad_right > 0:
            return x[..., self.pad_left : -self.pad_right]
        return x[..., self.pad_left :]


class _ONNXDownSample1d(nn.Module):
    def __init__(self, original, channels: int):
        super().__init__()
        self.lowpass = _ONNXLowPassFilter1d(original.lowpass, channels)

    def forward(self, x):
        return self.lowpass(x)


class _ONNXActivation1d(nn.Module):
    def __init__(self, original, channels: int):
        super().__init__()
        self.upsample = _ONNXUpSample1d(original.upsample, channels)
        self.downsample = _ONNXDownSample1d(original.downsample, channels)
        self.act = _ONNXSnake(original.act)

    def forward(self, x):
        x = self.upsample(x)
        x = self.act(x)
        x = self.downsample(x)
        return x


def _replace_for_onnx(module: nn.Module):
    for name, child in list(module.named_children()):
        if isinstance(child, (activations.Snake, activations.SnakeBeta)):
            setattr(module, name, _ONNXSnake(child))
            continue
        if child.__class__.__name__ == "Activation1d":
            alpha_param: Optional[torch.Tensor] = getattr(child.act, "alpha", None)
            if isinstance(alpha_param, torch.Tensor):
                channels = int(alpha_param.shape[0])
            else:
                channels = getattr(child.act, "in_features", None)
            if not isinstance(channels, int):
                raise RuntimeError("Unable to infer channel size for Activation1d")
            setattr(module, name, _ONNXActivation1d(child, channels))
            continue
        _replace_for_onnx(child)


def _verify_onnx(path: str, model: nn.Module, sample: torch.Tensor) -> bool:
    if not ONNX_AVAILABLE:
        print("❌ onnxruntime not present, skip verification.")
        return False
    sess = ORT_RUNTIME.InferenceSession(path)  # type: ignore[union-attr]
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    onnx_out = sess.run([output_name], {input_name: sample.cpu().numpy()})[0]
    with torch.no_grad():
        torch_out = model(sample).cpu().numpy()
    diff = abs(torch_out - onnx_out).mean()
    print(f"ONNX mean abs diff: {diff:.6e}")
    return diff < 1e-4


def export_bigvgan_onnx():
    print("=== Export BigVGAN v2 to ONNX ===")
    cfg = OmegaConf.load("checkpoints/config.yaml")
    model = bigvgan.BigVGAN.from_pretrained(cfg.vocoder.name, use_cuda_kernel=False)
    model.eval()
    model.remove_weight_norm()

    n_mels = cfg.s2mel["preprocess_params"]["spect_params"]["n_mels"]
    mel = torch.randn(1, n_mels, 1024)

    with torch.no_grad():
        ref = model(mel)
    print(f"Reference output shape: {ref.shape}")

    _replace_for_onnx(model)

    with torch.no_grad():
        fused = model(mel)
    diff = torch.norm(ref - fused) / (torch.norm(ref) + 1e-8)
    print(f"Activation replacement relative diff: {diff.item():.6e}")

    os.makedirs("outputs/onnx", exist_ok=True)
    onnx_path = os.path.join("outputs/onnx", "bigvgan.onnx")
    torch.onnx.export(
        model,
        (mel,),
        onnx_path,
        input_names=["mel"],
        output_names=["audio"],
        opset_version=16,
        do_constant_folding=True
    )
    print(f"ONNX model saved to {onnx_path}")

    if ONNX_AVAILABLE:
        _verify_onnx(onnx_path, model, mel)

    return True


if __name__ == "__main__":
    if export_bigvgan_onnx():
        print("✅ Export finished.")