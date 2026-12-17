"""Clip and context preview rendering for the annotation application."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

from ..asr.windows import plan_windows
from ..audio.decode import SAMPLE_RATE, decode_window_live
from ..audio.source import AudioDecodeError, DependencyError
from .models import AnnotationError, require_finite_number


DEFAULT_CONTEXT_SECONDS = 3.0
MAX_CONTEXT_SECONDS = 60.0
PLAYBACK_WINDOW_SECONDS = 30.0
MAX_PLAYBACK_SECONDS = 300.0


def render_playback_wav(plan: dict[str, Any]) -> bytes:
    """Decode a validated playback plan to a mono 16 kHz 16-bit PCM WAV."""
    segments = plan.get("segments")
    if not isinstance(segments, list) or not segments:
        raise AnnotationError("playback plan contains no audio segments")

    total_seconds = 0.0
    for index, segment in enumerate(segments, start=1):
        if not isinstance(segment, dict):
            raise AnnotationError(f"playback segment {index} must be an object")
        start = require_finite_number(
            segment.get("start_sec"), f"playback segment {index} start_sec"
        )
        end = require_finite_number(
            segment.get("end_sec"), f"playback segment {index} end_sec"
        )
        if start < 0.0 or end <= start:
            raise AnnotationError(
                f"playback segment {index} requires 0 <= start_sec < end_sec"
            )
        duration = segment.get("duration_seconds")
        if duration is not None and end > float(duration) + 1e-6:
            raise AnnotationError(
                f"playback segment {index} exceeds source duration {duration}"
            )
        total_seconds += end - start

    if total_seconds > MAX_PLAYBACK_SECONDS:
        raise AnnotationError(
            f"playback preview exceeds the {MAX_PLAYBACK_SECONDS:.0f} second limit"
        )

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - deployment check
        raise AnnotationError("numpy is required for audio preview") from exc

    chunks: list[Any] = []
    for index, segment in enumerate(segments, start=1):
        local_path_raw = segment.get("local_path")
        if not isinstance(local_path_raw, str) or not local_path_raw:
            raise AnnotationError(f"playback segment {index} has no local audio path")
        local_path = Path(local_path_raw)
        if segment.get("availability") != "available" or not local_path.is_file():
            raise AnnotationError(
                f"audio source is unavailable for playback segment {index}: {local_path}"
            )
        try:
            windows = plan_windows(
                float(segment["start_sec"]),
                float(segment["end_sec"]),
                PLAYBACK_WINDOW_SECONDS,
                0.0,
            )
            for window in windows:
                chunks.append(decode_window_live(local_path, window))
        except (AudioDecodeError, DependencyError, ValueError) as exc:
            raise AnnotationError(
                f"cannot decode playback segment {index} from {local_path}: {exc}"
            ) from exc

    if not chunks:
        raise AnnotationError("playback plan produced no audio")
    audio = np.concatenate(chunks).astype(np.float32, copy=False)
    pcm = np.rint(np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")

    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm.tobytes())
    return output.getvalue()
