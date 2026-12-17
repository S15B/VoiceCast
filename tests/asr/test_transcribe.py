from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from actor_voice_id.asr.engine import (
    ASR_SETTINGS,
    MODEL_REPO_IDS,
    ModelSnapshot,
    RuntimeHooks,
)
from actor_voice_id.asr.overlap import RawWord, WindowInference
from actor_voice_id.asr.transcribe import (
    DEFAULT_ASR_ROOT,
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL_CACHE_DIR,
    DEFAULT_RESULTS_DIR,
    PROJECT_ROOT,
    _find_repository_root,
    default_result_path,
    run_transcription,
)
from actor_voice_id.asr.windows import plan_windows
from actor_voice_id.audio.source import SourceProbe, _source_identity


REPO_ROOT = Path(__file__).resolve().parents[2]


def _copy_standalone_package(destination: Path) -> Path:
    package_root = destination / "site-packages"
    shutil.copytree(
        REPO_ROOT / "src" / "actor_voice_id",
        package_root / "actor_voice_id",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    return package_root


def _installed_environment(package_root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(package_root)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def _set_tree_read_only(root: Path) -> None:
    for dirpath, _, filenames in os.walk(root, topdown=False):
        for filename in filenames:
            os.chmod(Path(dirpath) / filename, 0o444)
        os.chmod(dirpath, 0o555)


def _restore_tree_permissions(root: Path) -> None:
    for dirpath, _, filenames in os.walk(root, topdown=False):
        os.chmod(dirpath, 0o755)
        for filename in filenames:
            os.chmod(Path(dirpath) / filename, 0o644)


class TranscribeTests(unittest.TestCase):
    def _make_runtime(
        self,
        root: Path,
        calls: dict[str, int],
        *,
        resolved_revision: str = "e" * 40,
        package_map: dict[str, str | None] | None = None,
        raw_offset_seconds: float = 0.5,
        usable_duration_seconds: float = 600.0,
    ) -> RuntimeHooks:
        model_dir = root / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
            (model_dir / name).write_bytes(b"x")
        versions = {"av": "test"} if package_map is None else dict(package_map)

        def probe(path: Path) -> SourceProbe:
            return SourceProbe(
                "mp3",
                44100,
                2,
                "stereo",
                "1/14112000",
                0.0,
                0.0,
                usable_duration_seconds,
                usable_duration_seconds,
            )

        def resolve(
            selector: str,
            cache_dir: Path,
            model_dir_arg: Path | None,
            revision: str,
            allow_download: bool,
        ) -> ModelSnapshot:
            return ModelSnapshot(
                selector,
                MODEL_REPO_IDS[selector],
                revision,
                resolved_revision,
                "snapshot_path",
                str(model_dir),
                1,
                1,
            )

        def load(snapshot: ModelSnapshot, threads: int):
            calls["load"] = calls.get("load", 0) + 1
            return {"loaded": True}

        def decode(path: Path, window):
            calls["decode"] = calls.get("decode", 0) + 1
            return [0.0]

        def transcribe(model, audio, settings, window):
            calls["transcribe"] = calls.get("transcribe", 0) + 1
            raw = [
                RawWord(
                    " слово",
                    raw_offset_seconds,
                    raw_offset_seconds + 0.2,
                    0.9,
                )
            ]
            return WindowInference(
                raw,
                "ru",
                0.99,
                window.duration_seconds,
                window.duration_seconds,
            )

        return RuntimeHooks(
            probe,
            resolve,
            load,
            decode,
            transcribe,
            lambda: dict(versions),
        )

    def test_default_paths_are_repository_rooted(self) -> None:
        self.assertEqual(PROJECT_ROOT, REPO_ROOT)
        self.assertEqual(DEFAULT_ASR_ROOT, REPO_ROOT / "data" / "pilot" / "asr")
        self.assertEqual(DEFAULT_CACHE_DIR, REPO_ROOT / "data" / "pilot" / "asr" / "cache")
        self.assertEqual(DEFAULT_MODEL_CACHE_DIR, REPO_ROOT / "data" / "pilot" / "asr" / "models")
        self.assertEqual(DEFAULT_RESULTS_DIR, REPO_ROOT / "data" / "pilot" / "asr" / "results")
        path = default_result_path(Path("/tmp/a.mp3"), 1.25, 31.5, "base")
        self.assertEqual(path.parent, DEFAULT_RESULTS_DIR)
        self.assertRegex(
            path.name,
            r"^a__1\.250-31\.500s__base__[0-9a-f]{16}\.json$",
        )
        self.assertEqual(
            path, default_result_path(Path("/tmp/a.mp3"), 1.25, 31.5, "base")
        )

    def test_repository_root_resolution_ignores_cwd_and_directory_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            renamed = root / "renamed-checkout"
            shutil.copytree(
                REPO_ROOT / "src" / "actor_voice_id",
                renamed / "src" / "actor_voice_id",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            shutil.copy2(REPO_ROOT / "pyproject.toml", renamed / "pyproject.toml")
            self.assertEqual(
                _find_repository_root(renamed / "src" / "actor_voice_id" / "asr" / "transcribe.py"),
                renamed.resolve(),
            )

            unrelated_cwd = root / "elsewhere"
            unrelated_cwd.mkdir()
            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(renamed / "src")
            completed = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    "-c",
                    "import actor_voice_id.asr.transcribe as t; print(t.PROJECT_ROOT)",
                ],
                cwd=unrelated_cwd,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(Path(completed.stdout.strip()), renamed.resolve())

    def test_installed_package_cli_help_and_parse_outside_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package_root = _copy_standalone_package(root)
            run_dir = root / "run"
            run_dir.mkdir()
            environment = _installed_environment(package_root)

            for subcommand in ("parse-fb2", "transcribe"):
                with self.subTest(subcommand=subcommand):
                    completed = subprocess.run(
                        [
                            sys.executable,
                            "-S",
                            "-m",
                            "actor_voice_id.cli",
                            subcommand,
                            "--help",
                        ],
                        cwd=run_dir,
                        env=environment,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    self.assertIn("usage: actor-voice-id", completed.stdout)
                    self.assertEqual(completed.stderr, "")

            path_script = textwrap.dedent(
                """\
                import json
                import os
                import sys
                import actor_voice_id
                import actor_voice_id.asr.transcribe as transcribe

                os.chdir(sys.argv[1])
                print(json.dumps({
                    "file": actor_voice_id.__file__,
                    "project_root": str(transcribe.PROJECT_ROOT.resolve()),
                    "asr_root": str(transcribe.DEFAULT_ASR_ROOT.resolve()),
                    "cache_dir": str(transcribe.DEFAULT_CACHE_DIR.resolve()),
                    "model_cache_dir": str(transcribe.DEFAULT_MODEL_CACHE_DIR.resolve()),
                    "results_dir": str(transcribe.DEFAULT_RESULTS_DIR.resolve()),
                }))
                """
            )
            completed = subprocess.run(
                [sys.executable, "-S", "-c", path_script, str(run_dir)],
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            paths = json.loads(completed.stdout)
            expected_asr_root = run_dir.resolve() / "data" / "pilot" / "asr"
            self.assertEqual(
                Path(paths["file"]).resolve(),
                (package_root / "actor_voice_id" / "__init__.py").resolve(),
            )
            self.assertEqual(Path(paths["project_root"]).resolve(), run_dir.resolve())
            self.assertEqual(Path(paths["asr_root"]).resolve(), expected_asr_root)
            self.assertEqual(Path(paths["cache_dir"]).resolve(), expected_asr_root / "cache")
            self.assertEqual(
                Path(paths["model_cache_dir"]).resolve(),
                expected_asr_root / "models",
            )
            self.assertEqual(
                Path(paths["results_dir"]).resolve(),
                expected_asr_root / "results",
            )

            fb2_path = run_dir / "book.fb2"
            fb2_path.write_text(
                "<FictionBook><body><section>"
                "<title><p>Сцена</p></title><p>— Привет!</p>"
                "</section></body></FictionBook>",
                encoding="utf-8",
            )
            output_path = run_dir / "out" / "records.jsonl"
            completed = subprocess.run(
                [
                    sys.executable,
                    "-S",
                    "-m",
                    "actor_voice_id.cli",
                    "parse-fb2",
                    str(fb2_path),
                    "--output",
                    str(output_path),
                    "--summary",
                ],
                cwd=run_dir,
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stdout, "")
            summary = json.loads(completed.stderr)
            self.assertEqual(summary["sections"], 1)
            self.assertEqual(summary["direct_speech_confident"], 1)
            records = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(records[0]["record_kind"], "document")
            self.assertEqual(records[-1]["record_kind"], "direct_speech")
            self.assertEqual(records[-1]["display_text"], "Привет!")

    def test_installed_package_explicit_paths_work_with_read_only_install(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package_root = _copy_standalone_package(root)
            run_dir = root / "run"
            run_dir.mkdir()
            (run_dir / "sample.mp3").write_bytes(b"synthetic-byte-source")
            environment = _installed_environment(package_root)
            package_files_before = sorted(
                str(path.relative_to(package_root)) for path in package_root.rglob("*")
            )

            script = textwrap.dedent(
                """\
                import contextlib
                import io
                import json
                from pathlib import Path

                import actor_voice_id
                import actor_voice_id.cli as cli
                from actor_voice_id.asr.engine import ModelSnapshot, RuntimeHooks
                from actor_voice_id.asr.overlap import RawWord, WindowInference
                from actor_voice_id.audio.source import SourceProbe

                root = Path.cwd()
                source = root / "sample.mp3"
                model_cache_dir = root / "explicit-models"
                cache_dir = root / "explicit-cache"
                output_path = root / "explicit-out" / "run.json"
                seen = {}

                def probe(path):
                    return SourceProbe(
                        "mp3", 44100, 2, "stereo", "1/14112000", 0.0, 0.0, 60.0, 60.0
                    )

                def resolve(selector, cache_dir_arg, model_dir_arg, revision, allow_download):
                    seen["model_cache_dir"] = str(cache_dir_arg)
                    return ModelSnapshot(
                        selector,
                        "repo",
                        revision,
                        "e" * 40,
                        "snapshot_path",
                        "/model",
                        1,
                        1,
                    )

                def load(snapshot, threads):
                    return object()

                def decode(path, window):
                    return [0.0]

                def transcribe(model, audio, settings, window):
                    return WindowInference(
                        [RawWord(" слово", 0.5, 0.7, 0.9)],
                        "ru",
                        0.99,
                        window.duration_seconds,
                        window.duration_seconds,
                    )

                real_run_transcription = cli.run_transcription

                def run_with_fake_runtime(*args, **kwargs):
                    kwargs["runtime"] = RuntimeHooks(
                        probe, resolve, load, decode, transcribe, lambda: {"av": "test"}
                    )
                    return real_run_transcription(*args, **kwargs)

                cli.run_transcription = run_with_fake_runtime
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    exit_code = cli.main([
                        "transcribe",
                        str(source),
                        "--start",
                        "0",
                        "--end",
                        "10",
                        "--cache-dir",
                        str(cache_dir),
                        "--model-cache-dir",
                        str(model_cache_dir),
                        "--output",
                        str(output_path),
                    ])
                print(json.dumps({
                    "package_file": actor_voice_id.__file__,
                    "exit_code": exit_code,
                    "stdout_summary": json.loads(stdout.getvalue()),
                    "model_cache_dir": seen.get("model_cache_dir"),
                    "cache_files": [
                        str(path.relative_to(root))
                        for path in cache_dir.rglob("*.json")
                    ],
                    "default_asr_root_exists": (root / "data" / "pilot" / "asr").exists(),
                }))
                """
            )
            try:
                _set_tree_read_only(package_root)
                completed = subprocess.run(
                    [sys.executable, "-S", "-c", script],
                    cwd=run_dir,
                    env=environment,
                    capture_output=True,
                    text=True,
                )
            finally:
                _restore_tree_permissions(package_root)

            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(completed.stdout)
            self.assertEqual(
                Path(result["package_file"]).resolve(),
                (package_root / "actor_voice_id" / "__init__.py").resolve(),
            )
            self.assertEqual(result["exit_code"], 0)
            self.assertEqual(result["stdout_summary"]["status"], "completed")
            self.assertEqual(result["stdout_summary"]["cache_misses"], 1)
            self.assertEqual(
                Path(result["model_cache_dir"]).resolve(),
                (run_dir / "explicit-models").resolve(),
            )
            output_path = run_dir / "explicit-out" / "run.json"
            self.assertEqual(
                Path(result["stdout_summary"]["output"]).resolve(),
                output_path.resolve(),
            )
            self.assertTrue(output_path.is_file())
            self.assertEqual(len(result["cache_files"]), 1)
            self.assertTrue(result["cache_files"][0].startswith("explicit-cache/"))
            self.assertFalse(result["default_asr_root_exists"])
            package_files_after = sorted(
                str(path.relative_to(package_root)) for path in package_root.rglob("*")
            )
            self.assertEqual(package_files_after, package_files_before)

    def test_requested_end_is_clamped_to_probed_usable_duration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "sample.mp3"
            source_path.write_bytes(b"synthetic-byte-source")
            calls: dict[str, int] = {}
            runtime = self._make_runtime(
                root,
                calls,
                raw_offset_seconds=0.0,
                usable_duration_seconds=3.0,
            )
            output_path = root / "out.json"
            events: list[dict[str, object]] = []
            result = run_transcription(
                source_path,
                0.0,
                30.0,
                model_selector="base",
                model_cache_dir=root / "models",
                model_dir=root / "model",
                cache_dir=root / "cache",
                output_path=output_path,
                cpu_threads=2,
                window_seconds=30.0,
                overlap_seconds=5.0,
                runtime=runtime,
                progress_callback=events.append,
            )

            self.assertEqual(result["windows"], 1)
            self.assertEqual(result["interval_seconds"], [0.0, 3.0])
            self.assertEqual(calls, {"load": 1, "decode": 1, "transcribe": 1})
            document = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(document["selection"]["requested_end_seconds"], 30.0)
            self.assertEqual(document["selection"]["effective_end_seconds"], 3.0)
            self.assertTrue(
                any(
                    event.get("phase") == "planned"
                    and event.get("clamped_end_sec") == 3.0
                    for event in events
                )
            )

    def test_end_to_end_fake_runtime_and_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "sample.mp3"
            source_path.write_bytes(b"synthetic-byte-source")
            model_dir = root / "model"
            model_dir.mkdir()
            for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
                (model_dir / name).write_bytes(b"x")
            calls = {"load": 0, "decode": 0, "transcribe": 0}

            def probe(path: Path) -> SourceProbe:
                return SourceProbe("mp3", 44100, 2, "stereo", "1/14112000", 0.0, 0.0, 60.0, 60.0)

            def resolve(selector, cache_dir, model_dir_arg, revision, allow_download):
                return ModelSnapshot(
                    selector, MODEL_REPO_IDS[selector], revision, "e" * 40,
                    "snapshot_path", str(model_dir), 1, 1,
                )

            def load(snapshot, threads):
                calls["load"] += 1
                return {"loaded": True}

            def decode(path, window):
                calls["decode"] += 1
                return [0.0] * window.samples

            def transcribe(model, audio, settings, window):
                calls["transcribe"] += 1
                raw = []
                for abs_start in (27.0, 27.4):
                    if window.start_seconds <= abs_start < window.end_seconds:
                        rel = abs_start - window.start_seconds
                        raw.append(RawWord(" да", rel, rel + 0.2, 0.8))
                if window.start_seconds <= 55.0 < window.end_seconds:
                    rel = 55.0 - window.start_seconds
                    raw.append(RawWord(" конец", rel, rel + 0.3, 0.8))
                return WindowInference(raw, "ru", 0.99, window.duration_seconds, window.duration_seconds)

            runtime = RuntimeHooks(probe, resolve, load, decode, transcribe, lambda: {"av": "test"})
            cache_dir = root / "cache"
            output_path = root / "out" / "run.json"
            kwargs = dict(
                model_selector="base",
                model_cache_dir=root / "models",
                model_dir=model_dir,
                cache_dir=cache_dir,
                output_path=output_path,
                cpu_threads=2,
                window_seconds=30.0,
                overlap_seconds=5.0,
                runtime=runtime,
            )
            first = run_transcription(source_path, 0.0, 60.0, **kwargs)
            self.assertEqual(first["cache_misses"], first["windows"])
            self.assertEqual(first["cache_hits"], 0)
            self.assertGreater(first["duplicates_matched"], 0)
            self.assertEqual(calls, {"load": 1, "decode": first["windows"], "transcribe": first["windows"]})
            self.assertNotIn("text", first)
            doc = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["runtime"]["compute_type"], "int8")
            self.assertEqual(doc["model"]["resolved_revision"], "e" * 40)
            self.assertEqual(doc["asr_settings"]["language"], "ru")
            self.assertIn("compute_seconds_per_window_audio_minute", doc["timings"])
            self.assertIn("run_total_seconds", doc["timings"])
            rec = doc["reconciliation"]
            self.assertEqual(
                rec["raw_window_word_count"]
                - rec["duplicates_matched"]
                - rec["conflicts_resolved"],
                rec["reconciled_word_count"],
            )
            self.assertTrue(all(w["start"] >= 0.0 and w["end"] <= 60.0 for w in doc["result"]["words"]))
            self.assertEqual(len([w for w in doc["result"]["words"] if w["word"].strip() == "да"]), 2)

            second = run_transcription(source_path, 0.0, 60.0, **kwargs)
            self.assertEqual(second["cache_hits"], second["windows"])
            self.assertEqual(second["cache_misses"], 0)
            self.assertEqual(second["words"], first["words"])
            self.assertEqual(second["inference_seconds"], 0.0)
            self.assertAlmostEqual(
                second["compute_inference_seconds"], first["compute_inference_seconds"], places=3
            )
            self.assertEqual(calls, {"load": 1, "decode": first["windows"], "transcribe": first["windows"]})

    def test_progress_callback_reports_windows_and_cache_hits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "sample.mp3"
            source_path.write_bytes(b"synthetic-byte-source")
            calls: dict[str, int] = {}
            runtime = self._make_runtime(root, calls, raw_offset_seconds=0.0)
            common = dict(
                model_selector="base",
                model_cache_dir=root / "models",
                model_dir=root / "model",
                cache_dir=root / "cache",
                output_path=root / "out" / "run.json",
                cpu_threads=2,
                window_seconds=30.0,
                overlap_seconds=5.0,
                runtime=runtime,
            )
            first_events: list[dict[str, object]] = []
            first = run_transcription(
                source_path, 0.0, 60.0, progress_callback=first_events.append, **common
            )
            second_events: list[dict[str, object]] = []
            second = run_transcription(
                source_path, 0.0, 60.0, progress_callback=second_events.append, **common
            )

            self.assertEqual(first["cache_misses"], first["windows"])
            self.assertEqual(second["cache_hits"], second["windows"])
            first_phases = [event.get("phase") for event in first_events]
            self.assertEqual(first_phases[0], "planned")
            self.assertIn("cache_ready", first_phases)
            self.assertIn("window_started", first_phases)
            self.assertIn("window_completed", first_phases)
            self.assertEqual(first_phases[-1], "completed")
            first_ready = next(event for event in first_events if event.get("phase") == "cache_ready")
            self.assertEqual(first_ready["cache_hits"], 0)
            self.assertEqual(first_ready["cache_misses"], first["windows"])
            second_ready = next(event for event in second_events if event.get("phase") == "cache_ready")
            self.assertEqual(second_ready["cache_hits"], second["windows"])
            self.assertEqual(second_ready["cache_misses"], 0)
            second_completed = [
                event for event in second_events if event.get("phase") == "window_completed"
            ]
            self.assertEqual(len(second_completed), second["windows"])
            self.assertTrue(all(event.get("cache_hit") is True for event in second_completed))

    def test_quantized_grid_cache_hit_matches_force_refresh_and_preserves_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "sample.mp3"
            source_path.write_bytes(b"synthetic-byte-source")
            calls: dict[str, int] = {}
            runtime = self._make_runtime(
                root, calls, raw_offset_seconds=0.0
            )
            common = dict(
                model_selector="base",
                model_cache_dir=root / "models",
                cache_dir=root / "cache",
                cpu_threads=2,
                runtime=runtime,
            )
            start_one, end_one = 0.00001, 10.00001
            start_two, end_two = 0.00002, 10.00002

            first = run_transcription(
                source_path,
                start_one,
                end_one,
                output_path=root / "first.json",
                **common,
            )
            cache_hit = run_transcription(
                source_path,
                start_two,
                end_two,
                output_path=root / "hit.json",
                **common,
            )
            refreshed = run_transcription(
                source_path,
                start_two,
                end_two,
                output_path=root / "refresh.json",
                force_refresh=True,
                **common,
            )

            self.assertEqual(first["cache_misses"], 1)
            self.assertEqual((cache_hit["cache_hits"], cache_hit["cache_misses"]), (1, 0))
            self.assertEqual(refreshed["cache_misses"], 1)
            self.assertEqual(calls, {"load": 2, "decode": 2, "transcribe": 2})

            first_doc = json.loads((root / "first.json").read_text(encoding="utf-8"))
            hit_doc = json.loads((root / "hit.json").read_text(encoding="utf-8"))
            refresh_doc = json.loads(
                (root / "refresh.json").read_text(encoding="utf-8")
            )
            self.assertEqual(hit_doc["result"]["words"], refresh_doc["result"]["words"])
            self.assertEqual(
                [word["start"] for word in hit_doc["result"]["words"]], [0.0]
            )
            self.assertEqual(
                hit_doc["result"]["words"][0]["end"],
                0.2,
            )

            for document, requested_start, requested_end in (
                (first_doc, start_one, end_one),
                (hit_doc, start_two, end_two),
                (refresh_doc, start_two, end_two),
            ):
                selection = document["selection"]
                self.assertEqual(
                    selection["requested_start_seconds"], requested_start
                )
                self.assertEqual(selection["requested_end_seconds"], requested_end)
                self.assertEqual(selection["effective_start_seconds"], 0.0)
                self.assertEqual(selection["effective_end_seconds"], 10.0)

    def test_invalid_and_malformed_cache_entries_are_recomputed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "sample.mp3"
            source_path.write_bytes(b"synthetic-byte-source")
            calls: dict[str, int] = {}
            runtime = self._make_runtime(root, calls)
            cache_dir = root / "cache"
            common = dict(
                model_selector="base",
                model_cache_dir=root / "models",
                cache_dir=cache_dir,
                cpu_threads=2,
                runtime=runtime,
            )

            first = run_transcription(
                source_path,
                0.0,
                60.0,
                output_path=root / "first.json",
                **common,
            )
            cache_files = sorted(cache_dir.rglob("*.json"))
            self.assertEqual(len(cache_files), first["windows"])
            target = cache_files[0]
            expected_words = json.loads(
                (root / "first.json").read_text(encoding="utf-8")
            )["result"]["words"]

            target.write_bytes(b"\xff\xfe\x00")
            second = run_transcription(
                source_path,
                0.0,
                60.0,
                output_path=root / "second.json",
                **common,
            )
            self.assertEqual(second["cache_misses"], 1)
            self.assertEqual(second["cache_hits"], first["windows"] - 1)
            self.assertEqual(calls["transcribe"], first["windows"] + 1)
            self.assertEqual(
                json.loads((root / "second.json").read_text(encoding="utf-8"))[
                    "result"
                ]["words"],
                expected_words,
            )

            entry = json.loads(target.read_text(encoding="utf-8"))
            entry["words"] = [{}]
            target.write_text(json.dumps(entry), encoding="utf-8")
            third = run_transcription(
                source_path,
                0.0,
                60.0,
                output_path=root / "third.json",
                **common,
            )
            self.assertEqual(third["cache_misses"], 1)
            self.assertEqual(third["cache_hits"], first["windows"] - 1)
            self.assertEqual(calls["transcribe"], first["windows"] + 2)
            self.assertEqual(
                json.loads((root / "third.json").read_text(encoding="utf-8"))[
                    "result"
                ]["words"],
                expected_words,
            )

    def test_default_result_path_fingerprint_covers_identity_and_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results_dir = root / "results"
            source_a = root / "one" / "episode.mp3"
            source_b = root / "two" / "episode.mp3"
            source_a.parent.mkdir()
            source_b.parent.mkdir()
            source_a.write_bytes(b"same")
            source_b.write_bytes(b"same")

            identity_a = _source_identity(source_a)
            identity_b = _source_identity(source_b)
            self.assertEqual(identity_a.sha256, identity_b.sha256)
            self.assertNotEqual(identity_a.path, identity_b.path)

            snapshot = ModelSnapshot(
                "base",
                MODEL_REPO_IDS["base"],
                "main",
                "e" * 40,
                "snapshot_path",
                "/models/snap",
                1,
                1,
            )
            other_snapshot = ModelSnapshot(
                "base",
                MODEL_REPO_IDS["base"],
                "main",
                "f" * 40,
                "snapshot_path",
                "/models/snap",
                1,
                1,
            )
            windows = plan_windows(1.00001, 10.0)
            options = dict(
                source=identity_a,
                windows=windows,
                snapshot=snapshot,
                package_versions={"av": "1"},
                cpu_threads=2,
                window_seconds=30.0,
                overlap_seconds=5.0,
                match_tolerance_seconds=0.6,
                conflict_tolerance_seconds=0.3,
            )

            with mock.patch(
                "actor_voice_id.asr.transcribe.DEFAULT_RESULTS_DIR", results_dir
            ):
                base_path = default_result_path(
                    source_a, 1.00001, 10.0, "base", **options
                )
                self.assertEqual(base_path.parent, results_dir)
                self.assertRegex(
                    base_path.name,
                    r"^episode__1\.000-10\.000s__base__[0-9a-f]{16}\.json$",
                )
                self.assertEqual(
                    base_path,
                    default_result_path(
                        source_a, 1.00001, 10.0, "base", **options
                    ),
                )

                # Identical bytes at a distinct path still get a distinct path.
                self.assertNotEqual(
                    base_path,
                    default_result_path(
                        source_b,
                        1.00001,
                        10.0,
                        "base",
                        **{**options, "source": identity_b},
                    ),
                )
                # Different contents change the fingerprint even at the same path and size.
                different_contents = type(identity_a)(
                    identity_a.path,
                    identity_a.size_bytes,
                    identity_a.mtime_ns,
                    "0" * 64,
                )
                self.assertNotEqual(
                    base_path,
                    default_result_path(
                        source_a,
                        1.00001,
                        10.0,
                        "base",
                        **{**options, "source": different_contents},
                    ),
                )
                # A different mtime alone is not part of result identity.
                same_content_new_mtime = type(identity_a)(
                    identity_a.path,
                    identity_a.size_bytes,
                    identity_a.mtime_ns + 1,
                    identity_a.sha256,
                )
                self.assertEqual(
                    base_path,
                    default_result_path(
                        source_a,
                        1.00001,
                        10.0,
                        "base",
                        **{**options, "source": same_content_new_mtime},
                    ),
                )

                # Values equal after rounding to 3 decimals differ on the sample grid.
                different_grid = default_result_path(
                    source_a,
                    1.0001,
                    10.0,
                    "base",
                    **{**options, "windows": plan_windows(1.0001, 10.0)},
                )
                self.assertEqual(
                    base_path.name.split("__")[1],
                    different_grid.name.split("__")[1],
                )
                self.assertNotEqual(base_path, different_grid)

                # Requested bounds that differ from the effective grid are provenance.
                same_grid_other_request = default_result_path(
                    source_a,
                    1.00002,
                    10.0,
                    "base",
                    **{
                        **options,
                        "windows": plan_windows(1.00002, 10.0),
                    },
                )
                self.assertNotEqual(base_path, same_grid_other_request)

                changed_asr_settings = copy.deepcopy(ASR_SETTINGS)
                changed_asr_settings["language"] = "en"
                variants = [
                    {"snapshot": other_snapshot},
                    {"cpu_threads": 3},
                    {"window_seconds": 20.0},
                    {"overlap_seconds": 3.0},
                    {"match_tolerance_seconds": 0.5},
                    {"conflict_tolerance_seconds": 0.2},
                    {"package_versions": {"av": "2"}},
                    {"asr_settings": changed_asr_settings},
                ]
                for variant in variants:
                    with self.subTest(variant=variant):
                        self.assertNotEqual(
                            base_path,
                            default_result_path(
                                source_a,
                                1.00001,
                                10.0,
                                "base",
                                **{**options, **variant},
                            ),
                        )

    def test_run_transcription_default_paths_ignore_cache_state_and_include_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "one" / "sample.mp3"
            source_path.parent.mkdir()
            source_path.write_bytes(b"identical-bytes")
            source_copy = root / "two" / "sample.mp3"
            source_copy.parent.mkdir()
            source_copy.write_bytes(b"identical-bytes")
            results_dir = root / "results"
            calls: dict[str, int] = {}
            runtime = self._make_runtime(root, calls)
            common = dict(
                model_selector="base",
                model_cache_dir=root / "models",
                cache_dir=root / "cache",
                cpu_threads=2,
                runtime=runtime,
            )

            with mock.patch(
                "actor_voice_id.asr.transcribe.DEFAULT_RESULTS_DIR", results_dir
            ):
                first = run_transcription(source_path, 0.0, 60.0, **common)
                cached = run_transcription(source_path, 0.0, 60.0, **common)
                self.assertEqual(first["output"], cached["output"])
                self.assertEqual(len(list(results_dir.glob("*.json"))), 1)
                self.assertEqual(cached["cache_misses"], 0)

                changed_runtime = run_transcription(
                    source_path, 0.0, 60.0, **{**common, "cpu_threads": 3}
                )
                self.assertNotEqual(changed_runtime["output"], first["output"])

                changed_model_runtime = self._make_runtime(
                    root, calls, resolved_revision="f" * 40
                )
                changed_model = run_transcription(
                    source_path,
                    0.0,
                    60.0,
                    **{**common, "runtime": changed_model_runtime},
                )
                self.assertNotEqual(changed_model["output"], first["output"])

                other_path = run_transcription(source_copy, 0.0, 60.0, **common)
                self.assertNotEqual(other_path["output"], first["output"])


if __name__ == "__main__":
    unittest.main()
