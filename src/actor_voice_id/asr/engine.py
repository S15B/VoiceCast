"""Model resolution, runtime hooks, ASR inference, and production adapter."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import math
import os
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..audio.decode import _decode_window_live
from ..audio.source import (
    DependencyError,
    SourceProbe,
    _probe_source_live,
    _sha256_file,
)
from .overlap import RawWord, WindowInference
from .windows import WindowSpec


DEFAULT_MODEL = "base"
MODEL_REPO_IDS = {
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
}
DEFAULT_CPU_THREADS = 4
MAX_CPU_THREADS = 8
ASR_SETTINGS: dict[str, Any] = {
    "language": "ru",
    "task": "transcribe",
    "beam_size": 5,
    "temperature": 0.0,
    "word_timestamps": True,
    "vad_filter": True,
    "vad_parameters": {
        "threshold": 0.5,
        "min_speech_duration_ms": 250,
        "min_silence_duration_ms": 2000,
        "speech_pad_ms": 400,
    },
    "condition_on_previous_text": False,
    "multilingual": False,  # faster-whisper per-segment detection off; model is multilingual, language=ru fixed
}
REQUIRED_DISTRIBUTIONS = (
    "av",
    "faster-whisper",
    "ctranslate2",
    "numpy",
    "onnxruntime",
    "huggingface-hub",
)
MODEL_ALLOW_PATTERNS = (
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
)


class ModelResolutionError(RuntimeError):
    """A requested local or cached ASR model could not be resolved."""


@dataclass(frozen=True)
class ModelSnapshot:
    selector: str
    repo_id: str
    requested_revision: str
    resolved_revision: str
    revision_source: str
    snapshot_dir: str
    model_bin_size_bytes: int | None
    model_bin_mtime_ns: int | None


@dataclass(frozen=True)
class RuntimeHooks:
    probe_source: Callable[[Path], SourceProbe]
    resolve_model: Callable[[str, Path, Path | None, str, bool], ModelSnapshot]
    load_model: Callable[[ModelSnapshot, int], Any]
    decode_window: Callable[[Path, WindowSpec], Any]
    transcribe_window: Callable[[Any, Any, dict[str, Any], WindowSpec], WindowInference]
    package_versions: Callable[[], dict[str, str | None]]


def _safe_package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for dist_name in REQUIRED_DISTRIBUTIONS:
        try:
            versions[dist_name] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            versions[dist_name] = None
    return versions


def _require_runtime_packages() -> None:
    module_by_dist = {
        "av": "av",
        "faster-whisper": "faster_whisper",
        "ctranslate2": "ctranslate2",
        "numpy": "numpy",
        "onnxruntime": "onnxruntime",
        "huggingface-hub": "huggingface_hub",
    }
    missing = [
        dist_name
        for dist_name, module_name in module_by_dist.items()
        if importlib.util.find_spec(module_name) is None
    ]
    if missing:
        raise DependencyError(
            "Missing Python packages for local ASR: "
            + ", ".join(missing)
            + ". Install with: uv sync --locked"
        )


def _configure_native_threads(cpu_threads: int) -> None:
    value = str(cpu_threads)
    for env_name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[env_name] = value


def _validate_model_dir(snapshot_dir: Path) -> None:
    required = ("model.bin", "config.json", "tokenizer.json")
    missing = [name for name in required if not (snapshot_dir / name).is_file()]
    if not any(path.is_file() for path in snapshot_dir.glob("vocabulary.*")):
        missing.append("vocabulary.*")
    if missing:
        raise ModelResolutionError(
            f"Model directory {snapshot_dir} is incomplete; missing: {', '.join(missing)}"
        )


def _snapshot_revision(snapshot_dir: Path) -> tuple[str, str]:
    if snapshot_dir.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", snapshot_dir.name):
        return snapshot_dir.name, "snapshot_path"
    model_names = {"model.bin", "config.json", "tokenizer.json", "preprocessor_config.json"}
    digest = hashlib.sha256()
    for path in sorted(snapshot_dir.iterdir()):
        if path.is_file() and (path.name in model_names or path.name.startswith("vocabulary.")):
            digest.update(f"{path.name}\0{_sha256_file(path)}\n".encode("utf-8"))
    return f"sha256:{digest.hexdigest()}", "local_files"


def _resolve_model_live(
    selector: str,
    model_cache_dir: Path,
    model_dir: Path | None,
    requested_revision: str,
    allow_download: bool,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> ModelSnapshot:
    if selector not in MODEL_REPO_IDS:
        raise ModelResolutionError(f"Unsupported model selector: {selector}")
    repo_id = MODEL_REPO_IDS[selector]
    cache_root = model_cache_dir.resolve()

    def report(**payload: Any) -> None:
        if progress_callback is not None:
            try:
                progress_callback(dict(payload))
            except Exception:
                pass

    if model_dir is not None:
        snapshot_dir = Path(model_dir).resolve()
        _validate_model_dir(snapshot_dir)
    else:
        from faster_whisper.utils import disabled_tqdm

        def get_snapshot(local_only: bool) -> Path:
            from huggingface_hub import snapshot_download

            report(
                phase="model_cache_check" if local_only else "model_download_started",
                selector=selector,
                repo_id=repo_id,
                revision=requested_revision,
                cache_dir=str(cache_root),
            )

            class ProgressTqdm:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    self.total = kwargs.get("total")
                    self.n = int(kwargs.get("initial") or 0)
                    self.unit = str(kwargs.get("unit") or "it")
                    self.desc = str(kwargs.get("desc") or "Downloading model")
                    self.format_dict: dict[str, Any] = {"rate": None}
                    self._lock = threading.Lock()

                def _emit(self) -> None:
                    with self._lock:
                        payload = {
                            "phase": "model_download",
                            "description": self.desc,
                            "bytes_done": self.n if self.unit == "B" else None,
                            "bytes_total": (
                                self.total
                                if self.unit == "B" and isinstance(self.total, (int, float))
                                else None
                            ),
                            "items_done": self.n if self.unit != "B" else None,
                            "items_total": (
                                self.total
                                if self.unit != "B" and isinstance(self.total, (int, float))
                                else None
                            ),
                        }
                    report(**payload)

                def update(self, n: int | float | None = 1) -> bool:
                    increment = int(n or 0)
                    with self._lock:
                        self.n += increment
                    self._emit()
                    return True

                def refresh(self) -> None:
                    self._emit()

                def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
                    if desc is not None:
                        self.desc = str(desc)
                    if refresh:
                        self._emit()

                def set_description_str(
                    self, desc: str | None = None, refresh: bool = True
                ) -> None:
                    self.set_description(desc, refresh=refresh)

                def set_postfix_str(self, *args: Any, **kwargs: Any) -> None:
                    return None

                def close(self) -> None:
                    return None

                def __enter__(self) -> "ProgressTqdm":
                    return self

                def __exit__(self, *args: Any) -> bool:
                    return False

            model_path = snapshot_download(
                repo_id,
                cache_dir=str(cache_root),
                revision=requested_revision,
                local_files_only=local_only,
                allow_patterns=list(MODEL_ALLOW_PATTERNS),
                tqdm_class=(
                    ProgressTqdm
                    if not local_only and progress_callback is not None
                    else disabled_tqdm
                ),
            )
            found = Path(model_path).resolve()
            _validate_model_dir(found)
            if not local_only:
                report(
                    phase="model_download_complete",
                    selector=selector,
                    repo_id=repo_id,
                    revision=requested_revision,
                    snapshot_dir=str(found),
                )
            return found

        try:
            snapshot_dir = get_snapshot(local_only=True)
        except (OSError, ModelResolutionError) as cache_error:
            if not allow_download:
                raise ModelResolutionError(
                    f"Model {repo_id}@{requested_revision} is not present in local cache "
                    f"{cache_root} or is incomplete. Pass --model-dir or --allow-download "
                    "(host: huggingface.co)."
                ) from cache_error
            try:
                snapshot_dir = get_snapshot(local_only=False)
            except Exception as exc:
                raise ModelResolutionError(
                    f"Failed to download {repo_id}@{requested_revision} from huggingface.co: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

    resolved_revision, revision_source = _snapshot_revision(snapshot_dir)
    if re.fullmatch(r"[0-9a-f]{40}", requested_revision) and resolved_revision != requested_revision:
        raise ModelResolutionError(
            f"Requested model revision {requested_revision} but resolved {resolved_revision}"
        )
    model_stat = (snapshot_dir / "model.bin").stat()
    snapshot = ModelSnapshot(
        selector=selector,
        repo_id=repo_id,
        requested_revision=requested_revision,
        resolved_revision=resolved_revision,
        revision_source=revision_source,
        snapshot_dir=str(snapshot_dir),
        model_bin_size_bytes=model_stat.st_size,
        model_bin_mtime_ns=model_stat.st_mtime_ns,
    )
    report(
        phase="model_ready",
        selector=selector,
        repo_id=repo_id,
        revision=requested_revision,
        resolved_revision=resolved_revision,
        snapshot_dir=str(snapshot_dir),
    )
    return snapshot


def _load_model_live(snapshot: ModelSnapshot, cpu_threads: int) -> Any:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise DependencyError("faster-whisper is required for ASR") from exc
    return WhisperModel(
        snapshot.snapshot_dir,
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
        num_workers=1,
        local_files_only=True,
    )


def _transcribe_window_live(
    model: Any,
    audio: Any,
    settings: dict[str, Any],
    window: WindowSpec,
) -> WindowInference:
    segments, info = model.transcribe(audio, **settings)
    raw_words: list[RawWord] = []
    for segment in segments:
        words = getattr(segment, "words", None) or []
        for word in words:
            raw_words.append(
                RawWord(
                    word=str(getattr(word, "word", "")),
                    start=float(word.start) if getattr(word, "start", None) is not None else math.nan,
                    end=float(word.end) if getattr(word, "end", None) is not None else math.nan,
                    probability=(
                        float(word.probability)
                        if getattr(word, "probability", None) is not None
                        else 0.0
                    ),
                )
            )
    language = getattr(info, "language", settings.get("language"))
    language_probability = getattr(info, "language_probability", None)
    duration = getattr(info, "duration", None)
    duration_after_vad = getattr(info, "duration_after_vad", None)
    return WindowInference(
        words=raw_words,
        language=str(language) if language is not None else None,
        language_probability=(
            float(language_probability) if language_probability is not None else None
        ),
        duration=float(duration) if duration is not None else None,
        duration_after_vad=(
            float(duration_after_vad) if duration_after_vad is not None else None
        ),
    )


def _build_production_runtime(
    cpu_threads: int,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> RuntimeHooks:
    _require_runtime_packages()
    _configure_native_threads(cpu_threads)

    def resolve_model(
        selector: str,
        model_cache_dir: Path,
        model_dir: Path | None,
        requested_revision: str,
        allow_download: bool,
    ) -> ModelSnapshot:
        return _resolve_model_live(
            selector,
            model_cache_dir,
            model_dir,
            requested_revision,
            allow_download,
            progress_callback=progress_callback,
        )

    return RuntimeHooks(
        probe_source=_probe_source_live,
        resolve_model=resolve_model,
        load_model=_load_model_live,
        decode_window=_decode_window_live,
        transcribe_window=_transcribe_window_live,
        package_versions=_safe_package_versions,
    )


package_versions = _safe_package_versions
require_runtime_packages = _require_runtime_packages
configure_native_threads = _configure_native_threads
validate_model_dir = _validate_model_dir
snapshot_revision = _snapshot_revision
resolve_model_live = _resolve_model_live
load_model_live = _load_model_live
transcribe_window_live = _transcribe_window_live
build_production_runtime = _build_production_runtime
