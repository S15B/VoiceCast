"""Bounded PyAV seeking and decoding to mono 16 kHz float32."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .source import AudioDecodeError, DependencyError, _stream_origin_seconds

if TYPE_CHECKING:
    from ..asr.windows import WindowSpec


SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_FORMAT = "fltp"
SEEK_PREROLL_SECONDS = 0.25
DECODE_STOP_GUARD_SECONDS = 0.10
MAX_UNDERRUN_SECONDS = 0.15


def _frame_abs_seconds(frame: Any, origin: float, fallback: float) -> float:
    pts = getattr(frame, "pts", None)
    time_base = getattr(frame, "time_base", None)
    if pts is not None and time_base is not None:
        return float(pts * time_base) - origin
    return fallback


def _seek_stream(container: Any, stream: Any, target_seconds: float) -> None:
    target = max(0.0, float(target_seconds))
    if stream.time_base is not None:
        offset = int(Fraction(target).limit_denominator(1_000_000) / stream.time_base)
        container.seek(offset, backward=True, any_frame=False, stream=stream)
    else:
        import av

        offset = int(target * float(av.time_base))
        container.seek(offset, backward=True, any_frame=False)


def _decode_window_live(path: Path, window: WindowSpec) -> Any:
    try:
        import av
        import numpy as np
    except ImportError as exc:
        raise DependencyError("av and numpy are required for decoding") from exc

    expected = window.samples
    with av.open(str(path), mode="r") as container:
        if not container.streams.audio:
            raise AudioDecodeError(f"No audio stream found in {path}")
        stream = container.streams.audio[0]
        origin = _stream_origin_seconds(container, stream)

        for preroll in (SEEK_PREROLL_SECONDS, max(2.0, SEEK_PREROLL_SECONDS)):
            target_seek = max(0.0, window.start_seconds - preroll)
            _seek_stream(container, stream, target_seek)
            resampler = av.AudioResampler(
                format=SAMPLE_FORMAT, layout="mono", rate=SAMPLE_RATE
            )
            chunks: list[Any] = []
            total_samples = 0
            base_time: float | None = None
            first_input_time: float | None = None
            latest_input_time = target_seek
            reached_guard = False

            for packet in container.demux(stream):
                for frame in packet.decode():
                    input_time = _frame_abs_seconds(
                        frame,
                        origin,
                        fallback=target_seek if first_input_time is None else latest_input_time,
                    )
                    if first_input_time is None:
                        first_input_time = input_time
                        if (
                            window.start_seconds > 15.0
                            and input_time < window.start_seconds - 15.0
                        ):
                            raise AudioDecodeError(
                                f"Seek for window {window.start_seconds:.3f}s landed too early "
                                f"at {input_time:.3f}s; refusing unbounded decode"
                            )
                    latest_input_time = max(latest_input_time, input_time)
                    outputs = resampler.resample(frame) or []
                    for out in outputs:
                        if base_time is None:
                            out_pts = getattr(out, "pts", None)
                            out_tb = getattr(out, "time_base", None)
                            if out_pts is not None and out_tb is not None:
                                base_time = float(out_pts * out_tb) - origin
                            else:
                                base_time = first_input_time
                        array = out.to_ndarray()
                        array = np.asarray(array, dtype=np.float32).reshape(-1)
                        array = np.clip(array, -1.0, 1.0)
                        if array.size:
                            chunks.append(array)
                            total_samples += int(array.size)
                    if (
                        base_time is not None
                        and base_time + total_samples / SAMPLE_RATE
                        >= window.end_seconds + DECODE_STOP_GUARD_SECONDS
                    ):
                        reached_guard = True
                        break
                    if (
                        input_time > window.end_seconds + 5.0
                        and base_time is not None
                        and base_time + total_samples / SAMPLE_RATE
                        < window.end_seconds - MAX_UNDERRUN_SECONDS
                    ):
                        raise AudioDecodeError(
                            f"Decoded timestamps passed window end {window.end_seconds:.3f}s "
                            "without sufficient resampled audio"
                        )
                if reached_guard:
                    break

            for out in resampler.resample(None) or []:
                if base_time is None:
                    out_pts = getattr(out, "pts", None)
                    out_tb = getattr(out, "time_base", None)
                    if out_pts is not None and out_tb is not None:
                        base_time = float(out_pts * out_tb) - origin
                    else:
                        base_time = first_input_time if first_input_time is not None else target_seek
                array = out.to_ndarray()
                array = np.asarray(array, dtype=np.float32).reshape(-1)
                array = np.clip(array, -1.0, 1.0)
                if array.size:
                    chunks.append(array)
                    total_samples += int(array.size)

            if base_time is None or first_input_time is None:
                raise AudioDecodeError(
                    f"No audio decoded for interval {window.start_seconds:.3f}-"
                    f"{window.end_seconds:.3f}s"
                )
            if base_time > window.start_seconds + 0.05 and preroll < 2.0:
                continue
            if base_time > window.start_seconds + 0.05:
                raise AudioDecodeError(
                    f"Seek landed after window start: first decoded output at "
                    f"{base_time:.3f}s for requested {window.start_seconds:.3f}s"
                )
            if not chunks:
                raise AudioDecodeError("Resampler produced no samples")
            audio = np.concatenate(chunks).astype(np.float32, copy=False)
            start_index = int(round((window.start_seconds - base_time) * SAMPLE_RATE))
            start_index = max(0, min(start_index, audio.size))
            available = audio.size - start_index
            if available < expected:
                missing = expected - available
                if missing > int(round(MAX_UNDERRUN_SECONDS * SAMPLE_RATE)):
                    raise AudioDecodeError(
                        f"Decoded audio underrun: got {available / SAMPLE_RATE:.3f}s, "
                        f"expected {expected / SAMPLE_RATE:.3f}s"
                    )
                piece = audio[start_index:]
                return np.pad(piece, (0, missing), mode="constant")
            return audio[start_index : start_index + expected].copy()

    raise AudioDecodeError("Failed to decode audio window")


frame_abs_seconds = _frame_abs_seconds
seek_stream = _seek_stream
decode_window_live = _decode_window_live
