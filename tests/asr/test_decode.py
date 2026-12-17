from __future__ import annotations

import array
import importlib.util
import math
import tempfile
import unittest
import wave
from fractions import Fraction
from pathlib import Path

from actor_voice_id.asr.windows import plan_windows
from actor_voice_id.audio.decode import _decode_window_live
from actor_voice_id.audio.source import _probe_source_live


def _write_synthetic_mp3(path: Path, *, seconds: float = 3.0) -> None:
    import av
    import numpy as np

    total_samples = int(seconds * 16_000)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libmp3lame", rate=16_000)
        stream.cctx.layout = "mono"
        stream.cctx.bit_rate = 64_000
        position = 0
        while position < total_samples:
            chunk = min(1600, total_samples - position)
            samples = np.zeros((1, chunk), dtype=np.int16)
            frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
            frame.sample_rate = 16_000
            frame.pts = position
            frame.time_base = Fraction(1, 16_000)
            for packet in stream.encode(frame):
                container.mux(packet)
            position += chunk
        for packet in stream.encode():
            container.mux(packet)


def _inflate_mp3_info_duration(path: Path, *, factor: int = 10) -> bool:
    data = bytearray(path.read_bytes())
    marker = data.find(b"Info")
    if marker < 0 or marker + 12 > len(data):
        return False
    flags = int.from_bytes(data[marker + 4 : marker + 8], "big")
    if not flags & 1:
        return False
    offset = marker + 8
    frame_count = int.from_bytes(data[offset : offset + 4], "big")
    data[offset : offset + 4] = (frame_count * factor).to_bytes(4, "big")
    path.write_bytes(data)
    return True


class DecodeTests(unittest.TestCase):
    def test_live_pyav_decode_synthetic_wav_if_available(self) -> None:
        if importlib.util.find_spec("av") is None or importlib.util.find_spec("numpy") is None:
            self.skipTest("av/numpy not installed")

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "tone.wav"
            rate = 44100
            samples = rate * 2
            values = array.array("h", (int(12000 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(samples)))
            stereo = array.array("h", (v for v in values for _ in (0, 1)))
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(2)
                handle.setsampwidth(2)
                handle.setframerate(rate)
                handle.writeframes(stereo.tobytes())
            windows = plan_windows(0.4, 1.4, 1.0, 0.0)
            self.assertEqual(len(windows), 1)
            audio = _decode_window_live(wav_path, windows[0])
            self.assertEqual(audio.shape, (16_000,))
            self.assertEqual(str(audio.dtype), "float32")
            self.assertLessEqual(float(abs(audio).max()), 1.0)

    def test_probe_uses_actual_end_when_mp3_header_duration_is_inflated(self) -> None:
        if importlib.util.find_spec("av") is None or importlib.util.find_spec("numpy") is None:
            self.skipTest("av/numpy not installed")

        with tempfile.TemporaryDirectory() as tmp:
            mp3_path = Path(tmp) / "inflated.mp3"
            _write_synthetic_mp3(mp3_path, seconds=3.0)
            if not _inflate_mp3_info_duration(mp3_path):
                self.skipTest("MP3 encoder did not write an Info duration header")

            probe = _probe_source_live(mp3_path)
            self.assertIsNotNone(probe.container_duration_seconds)
            self.assertGreater(probe.container_duration_seconds or 0.0, 10.0)
            self.assertIsNotNone(probe.usable_duration_seconds)
            self.assertAlmostEqual(
                probe.usable_duration_seconds or 0.0,
                3.03,
                delta=0.25,
            )

            windows = plan_windows(0.0, probe.usable_duration_seconds or 0.0, 30.0, 5.0)
            self.assertEqual(len(windows), 1)
            audio = _decode_window_live(mp3_path, windows[0])
            self.assertEqual(audio.shape, (windows[0].samples,))


if __name__ == "__main__":
    unittest.main()
