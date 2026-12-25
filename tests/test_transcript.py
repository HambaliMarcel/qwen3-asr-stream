"""--save: file formats, existing files, subtitle cues."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from datetime import datetime
from pathlib import Path

from qwen3_asr_stream.sealing import Sentence
from qwen3_asr_stream.transcript import Saves, plan_saves, subtitle_cues


def sentence(start, end, text, utterance=0, sound=""):
    return Sentence(start, end, "English", sound, text, utterance)


class SaveTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def save(self, name, *sentences, **options):
        paths = plan_saves([str(self.folder / name)], **options)
        with redirect_stderr(io.StringIO()):
            with Saves(paths, **options) as saves:
                for item in sentences:
                    saves.write(item)
        return paths[0].read_text(encoding="utf-8")

    def test_text_has_one_paragraph_per_utterance(self):
        text = self.save(
            "a.txt", sentence(0, 1, "one.", 1), sentence(1, 2, "two.", 1), sentence(5, 6, "three.", 2)
        )
        self.assertEqual(text, "one. two.\n\nthree.\n")

    def test_jsonl_has_one_sentence_per_line(self):
        text = self.save("a.jsonl", sentence(1.004, 2.5, "halo", sound="musik"))
        self.assertEqual(
            json.loads(text),
            {"start": 1.0, "end": 2.5, "language": "English", "sound": "musik", "text": "halo"},
        )

    def test_srt_and_vtt_carry_the_times(self):
        item = sentence(61.5, 64.0, "a <b> & c")
        self.assertEqual(self.save("a.srt", item), "1\n00:01:01,500 --> 00:01:04,000\na <b> & c\n\n")
        self.assertEqual(
            self.save("a.vtt", item),
            "WEBVTT\n\n00:01:01.500 --> 00:01:04.000\na &lt;b&gt; &amp; c\n\n",
        )

    def test_short_cues_do_not_overlap(self):
        text = self.save("a.srt", sentence(0, 0.3, "yes"), sentence(0.6, 0.9, "no"))
        self.assertIn("00:00:00,000 --> 00:00:01,000", text)
        self.assertIn("00:00:01,000 --> 00:00:02,000", text)

    def test_text_is_on_disk_as_soon_as_it_is_sealed(self):
        paths = plan_saves([str(self.folder / "a.txt")])
        saves = Saves(paths)
        self.addCleanup(lambda: saves.writers and saves.writers[0].stream.close())
        saves.write(sentence(0, 1, "already here"))
        self.assertEqual(paths[0].read_text(encoding="utf-8"), "already here")

    def test_an_existing_file_needs_overwrite_or_append(self):
        self.save("a.txt", sentence(0, 1, "old"))
        with self.assertRaisesRegex(ValueError, "--overwrite or --append"):
            plan_saves([str(self.folder / "a.txt")])
        self.assertEqual(self.save("a.txt", sentence(0, 1, "more"), append=True), "old\n\nmore\n")
        self.assertEqual(self.save("a.txt", sentence(0, 1, "new"), overwrite=True), "new\n")

    def test_append_repairs_a_line_cut_off_by_a_crash(self):
        (self.folder / "a.jsonl").write_bytes(b'{"text": "half')
        lines = self.save("a.jsonl", sentence(0, 1, "next"), append=True).splitlines()
        self.assertEqual(json.loads(lines[1])["text"], "next")

    def test_subtitles_cannot_be_appended(self):
        with self.assertRaisesRegex(ValueError, "--append"):
            plan_saves([str(self.folder / "a.srt")], append=True)

    def test_unknown_ending_is_refused(self):
        with self.assertRaisesRegex(ValueError, "must end in"):
            plan_saves([str(self.folder / "a.docx")])

    def test_a_folder_gets_a_dated_text_file(self):
        when = datetime(2030, 1, 2, 3, 4)
        for name in (str(self.folder), str(self.folder / "new") + "/"):
            self.assertEqual(plan_saves([name], now=when)[0].name, "2030-01-02 03-04.txt")


class CueTests(unittest.TestCase):
    def check(self, cues):
        for start, stop, lines in cues:
            self.assertLessEqual(len(lines), 2)
            self.assertTrue(all(len(line) <= 42 for line in lines), lines)
            self.assertGreaterEqual(round(stop - start, 3), 1.0)
            self.assertLessEqual(round(stop - start, 3), 7.0)
        for first, second in zip(cues, cues[1:]):
            self.assertLessEqual(first[1], second[0] + 1e-9)

    def test_long_sentence_is_split_and_time_shared_by_length(self):
        text = " ".join(["word"] * 60)
        cues = subtitle_cues(text, 10.0, 22.0)
        self.check(cues)
        self.assertEqual(" ".join(" ".join(lines) for _, _, lines in cues), text)
        self.assertEqual((cues[0][0], round(cues[-1][1], 3)), (10.0, 22.0))
        self.assertGreater(len(cues), 2)

    def test_slow_speech_is_split_so_no_cue_passes_seven_seconds(self):
        cues = subtitle_cues("we will sing this very slowly tonight", 0.0, 20.0)
        self.check(cues)
        self.assertEqual(len(cues), 3)

    def test_text_without_spaces_is_wrapped(self):
        cues = subtitle_cues("好" * 100, 0.0, 9.0)
        self.check(cues)
        self.assertEqual("".join("".join(lines) for _, _, lines in cues), "好" * 100)


if __name__ == "__main__":
    unittest.main()
