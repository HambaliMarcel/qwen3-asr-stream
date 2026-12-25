"""Minimal PANNs CNN6 (AudioSet tagging). Vendored from audioset_tagging_cnn."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Checkpoint weights for the torchlibrosa front-end. The same values are computed here.
_FRONT_END_PREFIXES = ("spectrogram_extractor.", "logmel_extractor.")


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """(n_mels, n_fft // 2 + 1) Slaney mel filters, as librosa.filters.mel builds them."""
    f_sp = 200.0 / 3.0  # Hz per mel below the knee
    knee_hz = 1000.0
    knee_mel = knee_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def to_mel(hz: float) -> float:
        return hz / f_sp if hz < knee_hz else knee_mel + np.log(hz / knee_hz) / logstep

    mels = np.linspace(to_mel(fmin), to_mel(fmax), n_mels + 2)
    edges = np.where(mels < knee_mel, mels * f_sp, knee_hz * np.exp(logstep * (mels - knee_mel)))
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    ramps = edges[:, None] - freqs[None, :]
    width = np.diff(edges)
    rising = -ramps[:-2] / width[:-1, None]
    falling = ramps[2:] / width[1:, None]
    bank = np.maximum(0.0, np.minimum(rising, falling))
    bank *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return bank.astype(np.float32)


def init_layer(layer: nn.Module) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if getattr(layer, "bias", None) is not None:
        layer.bias.data.fill_(0.0)


def init_bn(bn: nn.BatchNorm2d) -> None:
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvBlock5x5(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        init_layer(self.conv1)
        init_bn(self.bn1)

    def forward(self, input: torch.Tensor, pool_size=(2, 2), pool_type: str = "avg") -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(input)))
        if pool_type == "max":
            return F.max_pool2d(x, kernel_size=pool_size)
        if pool_type == "avg":
            return F.avg_pool2d(x, kernel_size=pool_size)
        raise ValueError(f"Unknown pool_type: {pool_type}")


class Cnn6(nn.Module):
    def __init__(
        self,
        sample_rate: int,
        window_size: int,
        hop_size: int,
        mel_bins: int,
        fmin: int,
        fmax: int,
        classes_num: int,
    ) -> None:
        super().__init__()
        self.n_fft = window_size
        self.hop_size = hop_size
        self.register_buffer("window", torch.hann_window(window_size), persistent=False)
        self.register_buffer(
            "mel",
            torch.from_numpy(mel_filterbank(sample_rate, window_size, mel_bins, fmin, fmax)),
            persistent=False,
        )
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = ConvBlock5x5(1, 64)
        self.conv_block2 = ConvBlock5x5(64, 128)
        self.conv_block3 = ConvBlock5x5(128, 256)
        self.conv_block4 = ConvBlock5x5(256, 512)
        self.fc1 = nn.Linear(512, 512, bias=True)
        self.fc_audioset = nn.Linear(512, classes_num, bias=True)
        init_bn(self.bn0)
        init_layer(self.fc1)
        init_layer(self.fc_audioset)

    def load_pretrained(self, state: dict) -> None:
        """Load a PANNs state_dict, dropping the front-end entries."""
        self.load_state_dict(
            {k: v for k, v in state.items() if not k.startswith(_FRONT_END_PREFIXES)}
        )

    def logmel(self, wave: torch.Tensor) -> torch.Tensor:
        """(batch, samples) to (batch, 1, frames, mel_bins) in dB."""
        spec = torch.stft(
            wave,
            n_fft=self.n_fft,
            hop_length=self.hop_size,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = spec.real**2 + spec.imag**2
        mel = power.transpose(1, 2) @ self.mel.T
        return (10.0 * torch.log10(torch.clamp(mel, min=1e-10))).unsqueeze(1)

    def forward(self, input: torch.Tensor, mixup_lambda=None) -> dict[str, torch.Tensor]:
        x = self.logmel(input)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)
        x = self.conv_block1(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = torch.mean(x, dim=3)
        x1, _ = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        embedding = F.dropout(x, p=0.5, training=self.training)
        clipwise_output = torch.sigmoid(self.fc_audioset(x))
        return {"clipwise_output": clipwise_output, "embedding": embedding}
