"""Torch implementation of the SeamlessM4T audio frontend."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union, cast

import numpy as np
import torch
import torch.nn.functional as F
import torch.onnx
from transformers import SeamlessM4TFeatureExtractor


class SeamlessM4TFrontend(torch.nn.Module):
    """Mirror of `SeamlessM4TFeatureExtractor._extract_fbank_features` implemented in torch."""

    def __init__(self, extractor: SeamlessM4TFeatureExtractor):
        super().__init__()
        self.frame_length = 400
        self.hop_length = 160
        self.fft_length = 512
        self.preemphasis = 0.97
        self.mel_floor = float(np.finfo(np.float32).eps)
        self.scale = float(2 ** 15)
        self.remove_dc_offset = True

        window = torch.from_numpy(extractor.window.astype(np.float32))
        mel_filters = torch.from_numpy(extractor.mel_filters.astype(np.float32))

        self.register_buffer("window", window)
        self.register_buffer("mel_filters", mel_filters)

        dft_real, dft_imag = self._create_dft_matrices()
        self.register_buffer("dft_real", dft_real)
        self.register_buffer("dft_imag", dft_imag)

    def _create_dft_matrices(self) -> Tuple[torch.Tensor, torch.Tensor]:
        freq_bins = self.fft_length // 2 + 1
        n = torch.arange(self.fft_length, dtype=torch.float32)
        k = torch.arange(freq_bins, dtype=torch.float32)
        angles = 2.0 * math.pi * n[:, None] * k[None, :] / float(self.fft_length)
        return torch.cos(angles), -torch.sin(angles)

    def _frame_waveform(self, audio: torch.Tensor) -> torch.Tensor:
        audio_2d = audio.unsqueeze(1).unsqueeze(2)
        frames = F.unfold(audio_2d, kernel_size=(1, self.frame_length), stride=(1, self.hop_length))
        return frames.transpose(1, 2)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.dim() != 2:
            raise ValueError("Expected audio tensor shaped (batch, time)")

        audio = audio.to(dtype=torch.float32) * self.scale
        frames = self._frame_waveform(audio)

        if self.remove_dc_offset:
            frames = frames - frames.mean(dim=-1, keepdim=True)

        preemphasized = torch.empty_like(frames)
        preemphasized[..., 0] = frames[..., 0] * (1.0 - self.preemphasis)
        preemphasized[..., 1:] = frames[..., 1:] - self.preemphasis * frames[..., :-1]

        window = self.window.view(1, 1, -1)
        padded = F.pad(preemphasized * window, (0, self.fft_length - self.frame_length))

        real = torch.matmul(padded, self.dft_real)
        imag = torch.matmul(padded, self.dft_imag)
        power_spec = real.square() + imag.square()

        mel = torch.matmul(power_spec, self.mel_filters)
        mel = torch.clamp(mel, min=self.mel_floor)
        return torch.log(mel)


class TorchSeamlessFeatureExtractor(torch.nn.Module):
    """Drop-in replacement for `SeamlessM4TFeatureExtractor.__call__` using torch ops only."""

    def __init__(
        self,
        pretrained_model: str = "facebook/w2v-bert-2.0",
        normalize: bool = True,
    ) -> None:
        super().__init__()
        backend = SeamlessM4TFeatureExtractor.from_pretrained(pretrained_model)
        self.frontend = SeamlessM4TFrontend(backend)
        self.frontend.eval()
        self.normalize = normalize
        self.stride = int(getattr(backend, "stride", 2))
        self.padding_value = float(getattr(backend, "padding_value", 0.0))

    @torch.no_grad()
    def forward(
        self,
        audio: torch.Tensor,
        sampling_rate: int = 16000,
        return_tensors: Optional[str] = "pt",
    ) -> Union[
        Dict[str, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor],
        Dict[str, np.ndarray],
    ]:
        if sampling_rate != 16000:
            raise ValueError("Only 16kHz audio is supported")

        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        if audio.dim() != 2:
            raise ValueError("Audio tensor must be rank 2")

        device = cast(torch.device, self.frontend.window.device)
        audio = audio.to(device)

        features = self.frontend(audio)
        if self.normalize:
            mean = features.mean(dim=1, keepdim=True)
            var = features.var(dim=1, unbiased=True, keepdim=True)
            features = (features - mean) / torch.sqrt(var + 1e-7)

        batch, frame_count, mel_bins = features.shape
        lengths = torch.full((batch,), frame_count, dtype=torch.long, device=device)
        max_frames = int(lengths.max().item())

        if self.stride and max_frames % self.stride:
            max_frames = ((max_frames + self.stride - 1) // self.stride) * self.stride

        padded = features.new_full((batch, max_frames, mel_bins), self.padding_value)
        attention = torch.zeros(batch, max_frames, dtype=torch.long, device=device)
        for idx in range(batch):
            valid = int(lengths[idx].item())
            padded[idx, :valid] = features[idx, :valid]
            attention[idx, :valid] = 1

        remainder = max_frames % self.stride if self.stride else 0
        if remainder:
            padded = padded[:, :-remainder, :]
            attention = attention[:, :-remainder]
            max_frames -= remainder

        reshaped = padded.view(batch, max_frames // self.stride, mel_bins * self.stride)
        indices = torch.arange(max_frames, device=device)
        keep = indices % self.stride == (self.stride - 1)
        reduced_attention = attention[:, keep]

        outputs: Dict[str, torch.Tensor] = {
            "input_features": reshaped,
            "attention_mask": reduced_attention,
        }

        if torch.onnx.is_in_onnx_export():
            return outputs["input_features"], outputs["attention_mask"]

        if return_tensors in (None, "pt"):
            return outputs
        if return_tensors == "np":
            return {
                key: value.cpu().numpy()
                for key, value in outputs.items()
            }
        raise ValueError(f"Unsupported return_tensors value: {return_tensors}")

