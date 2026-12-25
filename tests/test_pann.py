"""PANNs front-end, checkpoint handling and label choice. No checkpoint needed."""

from __future__ import annotations

import hashlib
import io
import pickle
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from qwen3_asr_stream import pann_cnn6
from qwen3_asr_stream.panns.labels import AUDIOSET_LABELS, SPEECH_LABELS

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs torch")
class MelTests(unittest.TestCase):
    def test_shape_band_edges_and_known_values(self):
        from qwen3_asr_stream.panns.cnn6_model import mel_filterbank

        bank = mel_filterbank(32000, 1024, 64, 50, 14000)
        self.assertEqual(bank.shape, (64, 513))
        self.assertEqual(bank.dtype, np.float32)
        used = np.flatnonzero(bank.sum(axis=0))
        self.assertEqual((used[0], used[-1]), (2, 447))  # 62.5 Hz to 13969 Hz
        self.assertTrue((bank >= 0).all())
        # Reference values from librosa.filters.mel with the same arguments.
        self.assertAlmostEqual(float(bank[0, 2]), 0.0042890897, places=8)
        self.assertAlmostEqual(float(bank[0, 3]), 0.0150118135, places=8)
        self.assertAlmostEqual(float(bank[32, 77]), 0.0048524993, places=8)
        self.assertAlmostEqual(float(bank[63, 430]), 0.0010059091, places=8)

    def test_logmel_shape(self):
        from qwen3_asr_stream.panns.cnn6_model import Cnn6

        model = Cnn6(32000, 1024, 320, 64, 50, 14000, 4)
        self.assertEqual(tuple(model.logmel(torch.zeros(1, 32000)).shape), (1, 1, 101, 64))


class CheckpointTests(unittest.TestCase):
    GOOD = b"checkpoint bytes"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.pth"
        for name, value in (
            ("CHECKPOINT_SIZE", len(self.GOOD)),
            ("CHECKPOINT_SHA256", hashlib.sha256(self.GOOD).hexdigest()),
        ):
            patch = mock.patch.object(pann_cnn6, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def fetch(self, served: bytes):
        with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(served)) as urlopen:
            with redirect_stderr(io.StringIO()):
                pann_cnn6._fetch_checkpoint(self.path)
        return urlopen

    def test_truncated_file_is_downloaded_again(self):
        self.path.write_bytes(self.GOOD[:4])
        self.fetch(self.GOOD)
        self.assertEqual(self.path.read_bytes(), self.GOOD)

    def test_bad_download_leaves_nothing_behind(self):
        for served in (self.GOOD[:4], self.GOOD.upper()):
            with self.assertRaises(RuntimeError):
                self.fetch(served)
            self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_good_file_is_not_downloaded(self):
        self.path.write_bytes(self.GOOD)
        self.fetch(b"").assert_not_called()

    @unittest.skipIf(torch is None, "needs torch")
    def test_loader_reads_tensors_and_refuses_other_objects(self):
        torch.save({"model": {"w": torch.ones(2)}}, self.path, _use_new_zipfile_serialization=False)
        self.assertEqual(pann_cnn6._load_checkpoint(self.path)["model"]["w"].tolist(), [1.0, 1.0])

        class Payload:
            def __reduce__(self):
                return (print, ("ran",))

        torch.save({"model": Payload()}, self.path, _use_new_zipfile_serialization=False)
        with redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(pickle.UnpicklingError):
                pann_cnn6._load_checkpoint(self.path)
        self.assertEqual(out.getvalue(), "")


@unittest.skipIf(torch is None, "needs torch")
class LabelTests(unittest.TestCase):
    def tag(self, **scores):
        out = torch.zeros(1, len(AUDIOSET_LABELS))
        for name, score in scores.items():
            out[0, AUDIOSET_LABELS.index(name)] = score
        tagger = pann_cnn6.PannCnn6Tagger()
        tagger._labels = AUDIOSET_LABELS
        tagger._model = lambda _wave: {"clipwise_output": out}
        return tagger.tag(np.zeros(16000, dtype=np.float32))

    def test_singing_can_be_a_companion_tag(self):
        for name in ("Singing", "Rapping", "Humming", "Choir", "Female singing"):
            tag = self.tag(**{name: 0.8})
            self.assertIsNotNone(tag, name)
            self.assertTrue(tag.is_companion, name)

    def test_speech_is_never_a_tag(self):
        self.assertIsNone(self.tag(Speech=0.9))

    def test_every_companion_label_exists(self):
        self.assertEqual(pann_cnn6.COMPANION_LABELS - set(AUDIOSET_LABELS), set())
        speech_like = {n for n in pann_cnn6.COMPANION_LABELS if n in SPEECH_LABELS}
        self.assertNotIn("Speech", speech_like)


if __name__ == "__main__":
    unittest.main()
