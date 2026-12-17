"""Audio source identity, hashing, duration probing, and PyAV inspection."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any


class DependencyError(RuntimeError):
    """Required Python runtime packages are unavailable."""


class AudioDecodeError(RuntimeError):
    """PyAV could not produce the requested bounded audio window."""


@dataclass(frozen=True)
class SourceIdentity:
    path: str
    size_bytes: int
    mtime_ns: int
    sha256: str


@dataclass(frozen=True)
class SourceProbe:
    codec_name: str
    sample_rate: int | None
    channels: int | None
    layout: str | None
    stream_time_base: str | None
    stream_start_time_seconds: float | None
    origin_seconds: float
    container_duration_seconds: float | None
    usable_duration_seconds: float | None


TAIL_PROBE_SECONDS = 30.0
DURATION_MISMATCH_TOLERANCE_SECONDS = 0.25


def _sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _source_identity(path: Path) -> SourceIdentity:
    resolved = path.resolve()
    stat = resolved.stat()
    return SourceIdentity(
        path=str(resolved),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        sha256=_sha256_file(resolved),
    )


def _stream_origin_seconds(container: Any, stream: Any) -> float:
    stream_start = getattr(stream, "start_time", None)
    time_base = getattr(stream, "time_base", None)
    if stream_start is not None and time_base is not None:
        return float(stream_start * time_base)
    container_start = getattr(container, "start_time", None)
    if container_start is not None:
        try:
            import av

            return float(container_start / av.time_base)
        except Exception:
            pass
    return 0.0


def _packet_end_seconds(packet: Any, fallback_time_base: Any) -> float | None:
    pts = getattr(packet, "pts", None)
    time_base = getattr(packet, "time_base", None) or fallback_time_base
    if pts is None or time_base is None:
        return None
    end = float(pts * time_base)
    duration = getattr(packet, "duration", None)
    if duration is not None and duration > 0:
        end += float(duration * time_base)
    return end


def _seek_audio_stream(container: Any, stream: Any, target_seconds: float) -> None:
    target = max(0.0, float(target_seconds))
    if stream.time_base is not None:
        offset = int(
            Fraction(target).limit_denominator(1_000_000) / stream.time_base
        )
        container.seek(offset, backward=True, any_frame=False, stream=stream)
        return
    import av

    container.seek(
        int(target * float(av.time_base)),
        backward=True,
        any_frame=False,
    )


def _last_packet_end_seconds(container: Any, stream: Any) -> float | None:
    last_end: float | None = None
    for packet in container.demux(stream):
        end = _packet_end_seconds(packet, stream.time_base)
        if end is not None and (last_end is None or end > last_end):
            last_end = end
    return last_end


def _actual_duration_seconds(
    container: Any,
    stream: Any,
    declared_duration: float | None,
    origin: float,
) -> float | None:
    if declared_duration is None or declared_duration <= 0.0:
        return None
    tail_target = max(
        0.0,
        declared_duration - min(TAIL_PROBE_SECONDS, declared_duration),
    )
    try:
        _seek_audio_stream(container, stream, origin + tail_target)
        tail_end = _last_packet_end_seconds(container, stream)
    except Exception:
        tail_end = None
    if tail_end is not None:
        relative_tail = tail_end - origin
        if abs(relative_tail - declared_duration) <= DURATION_MISMATCH_TOLERANCE_SECONDS:
            return declared_duration

    try:
        _seek_audio_stream(container, stream, 0.0)
        full_end = _last_packet_end_seconds(container, stream)
    except Exception:
        full_end = None
    if full_end is not None and full_end > origin:
        return full_end - origin
    if tail_end is not None and tail_end > origin:
        return tail_end - origin
    return declared_duration


def _probe_source_live(path: Path) -> SourceProbe:
    try:
        import av
    except ImportError as exc:
        raise DependencyError("av is required to probe MP3 input") from exc
    with av.open(str(path), mode="r") as container:
        if not container.streams.audio:
            raise AudioDecodeError(f"No audio stream found in {path}")
        stream = container.streams.audio[0]
        codec_context = stream.codec_context
        origin = _stream_origin_seconds(container, stream)
        container_duration: float | None = None
        if container.duration is not None and container.duration > 0:
            container_duration = float(container.duration) / float(av.time_base)
        usable_duration: float | None = None
        if stream.duration is not None and stream.duration > 0 and stream.time_base is not None:
            usable_duration = float(stream.duration * stream.time_base)
        elif container_duration is not None:
            usable_duration = max(0.0, container_duration - origin)
        actual_duration = _actual_duration_seconds(
            container,
            stream,
            usable_duration,
            origin,
        )
        if actual_duration is not None:
            usable_duration = actual_duration
        stream_start_seconds: float | None = None
        if stream.start_time is not None and stream.time_base is not None:
            stream_start_seconds = float(stream.start_time * stream.time_base)
        layout = getattr(codec_context, "layout", None)
        return SourceProbe(
            codec_name=str(getattr(codec_context, "name", "unknown")),
            sample_rate=getattr(codec_context, "sample_rate", None),
            channels=getattr(codec_context, "channels", None),
            layout=str(layout) if layout is not None else None,
            stream_time_base=str(stream.time_base) if stream.time_base is not None else None,
            stream_start_time_seconds=stream_start_seconds,
            origin_seconds=origin,
            container_duration_seconds=container_duration,
            usable_duration_seconds=usable_duration,
        )


# Public aliases for callers that do not use the legacy private names.
sha256_file = _sha256_file
source_identity = _source_identity
stream_origin_seconds = _stream_origin_seconds
probe_source_live = _probe_source_live
