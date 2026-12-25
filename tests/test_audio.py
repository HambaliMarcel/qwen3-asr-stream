from __future__ import annotations

import sys
import unittest
from unittest import mock

import numpy as np

from qwen3_asr_stream.audio import StreamResampler

try:
    from scipy.signal import resample_poly
except ImportError:
    resample_poly = None


def chirp(sr: int, sec: float = 1.0) -> np.ndarray:
    t = np.arange(int(sr * sec)) / sr
    return (0.5 * np.sin(2 * np.pi * (100 * t + 3000 * t * t))).astype(np.float32)


def in_blocks(sr: int, x: np.ndarray) -> np.ndarray:
    resampler = StreamResampler(sr)
    block = sr // 50  # 20 ms, as the microphone delivers it
    return np.concatenate([resampler.push(x[i : i + block]) for i in range(0, x.size, block)])


class StreamResamplerTests(unittest.TestCase):
    @unittest.skipIf(resample_poly is None, "needs scipy")
    def test_blocks_match_resampling_the_whole_signal(self):
        for sr, up, down in ((48000, 1, 3), (44100, 160, 441), (32000, 1, 2), (8000, 2, 1)):
            x = chirp(sr)
            out = in_blocks(sr, x)
            whole = resample_poly(x, up, down)
            self.assertGreater(out.size, 15900, sr)
            self.assertLess(float(np.abs(out - whole[: out.size]).max()), 1e-5, sr)

    def test_linear_fallback_has_no_seam(self):
        with mock.patch.dict(sys.modules, {"scipy.signal": None}):
            for sr in (48000, 44100):
                x = chirp(sr)
                out = in_blocks(sr, x)
                at = np.arange(out.size) * (sr / 16000)
                whole = np.interp(at, np.arange(x.size), x)
                self.assertGreater(out.size, 15900, sr)
                self.assertLess(float(np.abs(out - whole).max()), 1e-5, sr)


if __name__ == "__main__":
    unittest.main()
