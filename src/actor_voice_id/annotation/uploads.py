"""Streaming multipart/form-data parsing for local browser uploads."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import BinaryIO

from .models import AnnotationError


@dataclass(frozen=True)
class MultipartFile:
    field_name: str
    filename: str
    content_type: str
    temp_path: Path
    size_bytes: int
    content_sha256: str


@dataclass
class MultipartForm:
    fields: dict[str, list[str]]
    files: dict[str, list[MultipartFile]]

    def last(self, key: str, default: str = "") -> str:
        values = self.fields.get(key)
        return values[-1] if values else default

    def all(self, key: str) -> list[str]:
        return list(self.fields.get(key, []))


class _LimitedReader:
    def __init__(self, stream: BinaryIO, remaining: int) -> None:
        self.stream = stream
        self.remaining = remaining

    def readline(self) -> bytes:
        if self.remaining <= 0:
            return b""
        line = self.stream.readline(self.remaining)
        self.remaining -= len(line)
        return line


def _parse_boundary(content_type: str) -> bytes:
    message = Message()
    message["Content-Type"] = content_type
    if message.get_content_type() != "multipart/form-data":
        raise AnnotationError("expected multipart/form-data request body")
    boundary = message.get_param("boundary")
    if not isinstance(boundary, str) or not boundary:
        raise AnnotationError("multipart boundary is missing")
    return boundary.encode("latin-1")


def _trim_ending(data: bytes) -> bytes:
    if data.endswith(b"\r\n"):
        return data[:-2]
    if data.endswith(b"\n"):
        return data[:-1]
    return data


def parse_multipart_stream(
    stream: BinaryIO,
    content_length: int,
    content_type: str,
    *,
    temp_dir: Path,
) -> MultipartForm:
    """Parse multipart form data without buffering uploaded files in memory."""
    if content_length <= 0:
        raise AnnotationError("multipart body is empty")
    boundary = _parse_boundary(content_type)
    marker = b"--" + boundary
    end_marker = marker + b"--"
    temp_dir.mkdir(parents=True, exist_ok=True)
    reader = _LimitedReader(stream, content_length)
    fields: dict[str, list[str]] = {}
    files: dict[str, list[MultipartFile]] = {}
    created_temps: list[Path] = []
    try:
        first_line = reader.readline().rstrip(b"\r\n")
        if first_line != marker:
            raise AnnotationError("invalid multipart body: opening boundary not found")
        finished = False
        while not finished:
            header_lines: list[str] = []
            while True:
                raw_line = reader.readline()
                if not raw_line:
                    raise AnnotationError("invalid multipart body: unexpected end of headers")
                if raw_line in (b"\r\n", b"\n"):
                    break
                header_lines.append(raw_line.rstrip(b"\r\n").decode("utf-8", "replace"))

            part = Message()
            for line in header_lines:
                key, separator, value = line.partition(":")
                if separator:
                    part[key.strip()] = value.strip()
            if part.get_content_disposition() != "form-data":
                raise AnnotationError("multipart part is missing form-data disposition")
            name = part.get_param("name", header="content-disposition")
            if not isinstance(name, str) or not name:
                raise AnnotationError("multipart field name is missing")
            filename = part.get_filename()
            raw_filename = part.get_param("filename", header="content-disposition")
            is_file_part = filename is not None or raw_filename is not None
            part_content_type = part.get_content_type() if part.get("Content-Type") else "application/octet-stream"

            temp_handle = None
            temp_path: Path | None = None
            digest = hashlib.sha256()
            size_bytes = 0
            text_chunks: list[bytes] = []
            if is_file_part:
                temp_handle = tempfile.NamedTemporaryFile(
                    mode="wb", dir=temp_dir, prefix=".upload-", delete=False
                )
                temp_path = Path(temp_handle.name)
                created_temps.append(temp_path)
            pending = b""
            while True:
                raw_line = reader.readline()
                if not raw_line:
                    raise AnnotationError("invalid multipart body: closing boundary not found")
                stripped = raw_line.rstrip(b"\r\n")
                if stripped in (marker, end_marker):
                    data = _trim_ending(pending)
                    if temp_handle is not None:
                        temp_handle.write(data)
                        digest.update(data)
                        size_bytes += len(data)
                    elif data:
                        text_chunks.append(data)
                    finished = stripped == end_marker
                    break
                if pending:
                    if temp_handle is not None:
                        temp_handle.write(pending)
                        digest.update(pending)
                        size_bytes += len(pending)
                    else:
                        text_chunks.append(pending)
                pending = raw_line

            if temp_handle is not None and temp_path is not None:
                temp_handle.close()
                if is_file_part and (filename or "").strip():
                    upload = MultipartFile(
                        field_name=name,
                        filename=str(filename or raw_filename or "upload.bin"),
                        content_type=part_content_type,
                        temp_path=temp_path,
                        size_bytes=size_bytes,
                        content_sha256=digest.hexdigest(),
                    )
                    files.setdefault(name, []).append(upload)
                    created_temps.remove(temp_path)
                else:
                    temp_path.unlink(missing_ok=True)
                    created_temps = [path for path in created_temps if path != temp_path]
            else:
                raw_value = b"".join(text_chunks)
                try:
                    decoded = raw_value.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise AnnotationError(
                        f"multipart field {name!r} is not valid UTF-8"
                    ) from exc
                fields.setdefault(name, []).append(decoded)
        return MultipartForm(fields=fields, files=files)
    except Exception:
        for path in created_temps:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
