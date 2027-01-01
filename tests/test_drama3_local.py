# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy"]
# ///
"""Tests of drama3_local.py that need no model: uv run tests/test_drama3_local.py"""
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "drama3"))
import drama3_local as d


def write_wav(path, pcm, rate=44100):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.asarray(pcm) * 32767).astype("<i2").tobytes())


class Patch(unittest.TestCase):
    def test_the_script_holds_the_same_patch(self):
        patch = (ROOT / "speech-cpp-low-memory" / "mmap.patch").read_bytes()
        self.assertEqual(d.PATCH.encode(), patch)

    def test_the_check_and_readme_name_the_same_commit(self):
        for name in ("check.sh", "README.md"):
            self.assertIn(d.COMMIT, (ROOT / "speech-cpp-low-memory" / name).read_text(encoding="utf-8"))


class Build(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.src = Path(folder.name) / "src"
        self.commands = []
        self.fail_on = None
        for target, value in (("run", self.fake_run), ("shutil.which", lambda tool: tool)):
            p = mock.patch.object(d, target, value) if "." not in target else mock.patch("drama3_local." + target, value)
            p.start()
            self.addCleanup(p.stop)

    def fake_run(self, *cmd, **kw):
        cmd = [str(c) for c in cmd]
        self.commands.append(cmd)
        if self.fail_on and self.fail_on in cmd:
            raise RuntimeError("stopped")
        if "--build" in cmd:
            (self.src / "build").mkdir(exist_ok=True)
            (self.src / "build" / "speech").touch()

    def test_a_finished_build_is_reused(self):
        d.build_low_memory(self.src)
        self.commands.clear()
        self.assertEqual(d.build_low_memory(self.src), self.src / "build" / "speech")
        self.assertEqual(self.commands, [])

    def test_a_changed_patch_or_commit_is_built_again(self):
        for name in ("PATCH", "COMMIT"):
            d.build_low_memory(self.src)
            self.commands.clear()
            with mock.patch.object(d, name, "changed"):
                d.build_low_memory(self.src)
            self.assertTrue(any("--build" in c for c in self.commands), name)

    def test_a_build_that_stopped_is_built_again(self):
        d.build_low_memory(self.src)
        with mock.patch.object(d, "PATCH", "changed"):
            self.fail_on = "--build"
            with self.assertRaises(RuntimeError):
                d.build_low_memory(self.src)
            self.fail_on = None
            self.commands.clear()
            d.build_low_memory(self.src)
        self.assertTrue(any("--build" in c for c in self.commands))


class Audio(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.wav = Path(folder.name) / "a.wav"

    def test_level_returns_the_length_and_sets_the_loudness(self):
        write_wav(self.wav, 0.5 * np.sin(np.arange(88200) * 0.05))
        self.assertAlmostEqual(d.level(self.wav), 2.0)
        with wave.open(str(self.wav)) as f:
            pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768
        voiced = pcm[np.abs(pcm) > 0.01]
        self.assertAlmostEqual(float(np.sqrt(np.mean(voiced ** 2))), 0.1, places=2)

    def test_silence_and_an_empty_clip_are_refused(self):
        for pcm in (np.zeros(1000), []):
            write_wav(self.wav, pcm)
            with self.assertRaises(SystemExit):
                d.level(self.wav)

    def test_the_speed_line(self):
        self.assertEqual(d.speed_line("a.wav", 35.0, 245.0),
                         "a.wav: 35.0s of audio in 245s, 7.0s for each second of audio, loading included")


if __name__ == "__main__":
    unittest.main()
