"""Standard-library local web application for the annotation library."""

from __future__ import annotations

import base64
import binascii
import html
import io
import json
import math
import re
import sys
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlencode, urlparse

from ..artifacts import write_json
from .library import (
    LABEL_COMPLETENESS_FILTERS,
    REVIEW_STATE_FILTERS,
    AnnotationLibrary,
    QueueFilters,
    normalize_queue_filters,
)
from .models import (
    AnnotationError,
    AnnotationImportError,
    AnnotationNotFoundError,
    REVIEW_SEGMENT_SOURCES,
    canonical_json,
    sha256_text,
    utc_now,
    validate_identifier,
)
from .playback import DEFAULT_CONTEXT_SECONDS, MAX_CONTEXT_SECONDS, render_playback_wav
from .preparation import (
    PreparationPipeline,
    default_model_cache_dir,
    suggest_audio_groups,
)
from .uploads import MultipartFile, MultipartForm, parse_multipart_stream


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _json_for_script(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def _split_lines(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [line.strip() for line in str(value).splitlines() if line.strip()]


def _split_sections(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        raw_parts = [str(item) for item in value]
    else:
        raw_parts = str(value).replace("\n", ",").split(",")
    parts: list[str] = []
    for raw_part in raw_parts:
        cleaned = raw_part.strip()
        if cleaned and cleaned not in parts:
            parts.append(cleaned)
    return parts or None


def _target_kind_filter(value: Any) -> str | None:
    return value if value in ("direct_speech", "paragraph") else None


def _form_bool(form: dict[str, str], key: str) -> bool | None:
    if key not in form:
        return None
    raw = str(form.get(key, "")).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off", ""):
        return False
    raise AnnotationError(f"{key} must be boolean")


def _format_seconds(value: Any) -> str:
    if value is None:
        return "?"
    try:
        return f"{float(value):.3f} s"
    except (TypeError, ValueError):
        return str(value)


def _format_bytes(value: Any) -> str:
    try:
        size = float(value)
    except (TypeError, ValueError):
        return "?"
    if size >= 1024 ** 3:
        return f"{size / 1024 ** 3:.2f} ГБ"
    if size >= 1024 ** 2:
        return f"{size / 1024 ** 2:.1f} МБ"
    if size >= 1024:
        return f"{size / 1024:.0f} КБ"
    return f"{size:.0f} Б"


_PREPARATION_PHASE_LABELS = {
    "planned": "Подготовка окон распознавания",
    "source_hashing": "Хеширование исходного MP3",
    "source_probing": "Проверка аудиофайла",
    "model_cache_check": "Проверка локального кэша модели",
    "model_cache_reused": "Используется существующий кэш модели",
    "model_resolving": "Поиск модели",
    "model_download_started": "Начинается загрузка модели",
    "model_download": "Загрузка модели",
    "model_download_complete": "Модель загружена",
    "model_loading": "Загрузка модели в память",
    "model_resolved": "Модель найдена",
    "model_ready": "Модель готова",
    "cache_ready": "Проверка кэша ASR",
    "window_started": "Распознавание окна",
    "window_completed": "Распознавание окна",
    "reconciling": "Объединение окон ASR",
    "part_completed": "Часть распознана",
    "starting": "Подготовка выравнивания",
    "loading_book": "Загрузка книги",
    "loading_asr": "Загрузка ASR",
    "targets_selected": "Подбор целей",
    "streams_aligned": "Выравнивание текста",
    "evaluating_targets": "Оценка целей",
    "writing": "Запись результата",
    "completed": "Завершено",
    "failed": "Ошибка",
}


def _badge(label: str, kind: str = "neutral") -> str:
    return f'<span class="badge {kind}">{_esc(label)}</span>'


_STYLE = """
:root {
  color-scheme: light;
  --bg: #f4f1ea;
  --panel: #fffdf8;
  --ink: #25231f;
  --muted: #6c665d;
  --line: #d9d2c5;
  --accent: #1f5d52;
  --accent-ink: #ffffff;
  --warn-bg: #fff2cf;
  --warn-ink: #704e00;
  --bad-bg: #fde2df;
  --bad-ink: #7a2117;
  --ok-bg: #dcefe5;
  --ok-ink: #17523f;
  --info-bg: #e1edf6;
  --info-ink: #1c4864;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 16px/1.5 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
header.top {
  background: #223b35;
  color: #fff;
  padding: 0.8rem 1.25rem;
}
header.top .wrap { display: flex; align-items: center; gap: 1.25rem; flex-wrap: wrap; }
header.top a { color: #e7f4ef; text-decoration: none; font-weight: 600; }
header.top a:hover { text-decoration: underline; }
header.top .brand { font-size: 1.08rem; margin-right: auto; }
main { max-width: 1120px; margin: 0 auto; padding: 1.25rem; }
h1 { font-size: 1.65rem; line-height: 1.2; margin: 0 0 0.8rem; }
h2 { font-size: 1.2rem; margin: 1.4rem 0 0.7rem; }
h3 { font-size: 1.02rem; margin: 0 0 0.5rem; }
p { margin: 0.45rem 0; }
.muted { color: var(--muted); }
.panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 1rem;
  margin: 0.85rem 0;
  box-shadow: 0 1px 2px rgba(0,0,0,0.03);
}
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 0.75rem; }
.stat { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 0.8rem; }
.stat .value { font-size: 1.55rem; font-weight: 750; }
.stat .label { color: var(--muted); font-size: 0.9rem; }
.notice, .error, .warning {
  border-radius: 8px;
  padding: 0.75rem 0.9rem;
  margin: 0.8rem 0;
  border: 1px solid transparent;
}
.notice { background: var(--ok-bg); color: var(--ok-ink); border-color: #acd3bf; }
.error { background: var(--bad-bg); color: var(--bad-ink); border-color: #e5aaa2; }
.warning { background: var(--warn-bg); color: var(--warn-ink); border-color: #e2c97f; }
.badge {
  display: inline-block;
  border-radius: 999px;
  padding: 0.12rem 0.5rem;
  font-size: 0.78rem;
  font-weight: 650;
  white-space: nowrap;
  margin: 0 0.2rem 0.2rem 0;
}
.badge.neutral { background: #ebe6dc; color: #4e4a42; }
.badge.ok { background: var(--ok-bg); color: var(--ok-ink); }
.badge.warn { background: var(--warn-bg); color: var(--warn-ink); }
.badge.bad { background: var(--bad-bg); color: var(--bad-ink); }
.badge.info { background: var(--info-bg); color: var(--info-ink); }
table { width: 100%; border-collapse: collapse; }
th, td { text-align: left; vertical-align: top; padding: 0.55rem 0.6rem; border-bottom: 1px solid var(--line); }
th { color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.03em; }
tr:last-child td { border-bottom: 0; }
a { color: var(--accent); }
.button, button {
  display: inline-block;
  background: var(--accent);
  color: var(--accent-ink);
  border: 1px solid var(--accent);
  border-radius: 7px;
  padding: 0.5rem 0.8rem;
  font: inherit;
  font-weight: 650;
  text-decoration: none;
  cursor: pointer;
}
.button.secondary, button.secondary { background: var(--panel); color: var(--accent); }
button:disabled { opacity: 0.55; cursor: not-allowed; }
form.stack { display: grid; gap: 0.75rem; }
.field { display: grid; gap: 0.25rem; }
.field label { font-weight: 650; }
input[type=text], input[type=number], select, textarea {
  width: 100%;
  border: 1px solid #bfb7a8;
  border-radius: 7px;
  padding: 0.5rem 0.6rem;
  background: #fff;
  color: var(--ink);
  font: inherit;
}
textarea { min-height: 5.5rem; resize: vertical; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.88rem; }
.two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 0.75rem; }
.paragraph {
  background: #fffdf8;
  border-left: 4px solid var(--accent);
  padding: 0.85rem 1rem;
  margin: 0.65rem 0;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.08rem;
}
.paragraph.neighbor { border-left-color: #b4aa99; color: #5f594f; font-size: 0.98rem; }
mark { background: #ffe28a; color: inherit; padding: 0.02em 0.1em; border-radius: 2px; }
.segments { width: 100%; }
.segments code { font-size: 0.86rem; }
.mono { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.88rem; }
.meta-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.4rem 1rem; }
.meta-grid dt { color: var(--muted); font-size: 0.82rem; }
.meta-grid dd { margin: 0 0 0.5rem; }
.pager { display: flex; gap: 0.75rem; align-items: center; margin-top: 0.8rem; flex-wrap: wrap; }
.inline-form { display: inline; }
.review-nav { display: flex; gap: 0.6rem; align-items: center; flex-wrap: wrap; margin: 0.8rem 0; }
.review-nav .progress { margin-left: auto; color: var(--muted); }
.segment-editor input[type=number] { width: 8.5rem; }
.segment-editor td { vertical-align: middle; }
.segment-editor .source-meta { color: var(--muted); font-size: 0.82rem; }
.segments .filename { display: block; max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.segments .source-meta { max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.playback-controls { display: flex; gap: 0.6rem; align-items: end; flex-wrap: wrap; margin: 0.9rem 0; }
.playback-controls .field { max-width: 12rem; }
.meta-flags { display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; margin: 0.8rem 0; }
.meta-flags label { display: inline-flex; gap: 0.4rem; align-items: center; font-weight: 600; }
.filters { display: flex; gap: 0.75rem; align-items: end; flex-wrap: wrap; }
.filters .field { min-width: 180px; }
.queue-filters { padding: 0.7rem 0.8rem; margin: 0.65rem 0; }
.queue-filters .queue-filter-top { display: flex; gap: 0.5rem; align-items: end; flex-wrap: wrap; }
.queue-filters .queue-filter-top .field { min-width: 190px; gap: 0.15rem; }
.queue-filters .queue-filter-top label { font-size: 0.82rem; }
.queue-filters input[type=text], .queue-filters input[type=number], .queue-filters select { padding: 0.32rem 0.44rem; border-radius: 5px; font-size: 0.82rem; }
.queue-match-count { font-size: 1.05rem; margin: 0.65rem 0; }
.advanced-filters { margin-top: 0.55rem; border-top: 1px solid var(--line); padding-top: 0.55rem; }
.advanced-filters > summary { list-style: none; display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.3rem 0.55rem; font-size: 0.86rem; user-select: none; }
.advanced-filters > summary::-webkit-details-marker { display: none; }
.advanced-filters > summary::before { content: "▸"; font-weight: 800; }
.advanced-filters[open] > summary::before { content: "▾"; }
.advanced-filters > summary .badge { font-size: 0.7rem; padding: 0.08rem 0.4rem; margin: 0; }
.advanced-filter-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 0.45rem; margin-top: 0.55rem; align-items: start; }
.filter-group { border: 1px solid var(--line); border-radius: 7px; padding: 0.4rem 0.5rem 0.45rem; margin: 0; background: #fff; display: grid; gap: 0.3rem; min-width: 0; min-inline-size: 0; align-content: start; }
.filter-group legend { font-weight: 700; font-size: 0.78rem; padding: 0 0.25rem; line-height: 1.15; }
.filter-group .field { min-width: 0; }
.filter-group .field { gap: 0.1rem; }
.filter-group .field > label { font-size: 0.73rem; line-height: 1.15; font-weight: 650; color: var(--muted); }
.filter-row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.35rem; }
.filter-actions { display: flex; gap: 0.45rem; align-items: center; flex-wrap: wrap; margin-top: 0.5rem; }
.filter-actions button, .filter-actions .button { padding: 0.38rem 0.68rem; font-size: 0.86rem; }
.queue-filters .combobox-control { gap: 0.2rem; }
.queue-filters .combobox-input { padding: 0.3rem 0.4rem; font-size: 0.8rem; }
.queue-filters .combobox-toggle { padding: 0.22rem 0.34rem; min-width: 1.6rem; font-size: 0.78rem; }
.queue-filters .picker-hint { font-size: 0.69rem; line-height: 1.22; margin: 0; }
.queue-search-field .picker-hint { min-height: 0.8rem; }
#review-player { width: 100%; margin-top: 0.6rem; }
#locator-player { width: 100%; margin-top: 0.6rem; }
#manual-locator { border: 1px solid var(--line); background: #fbfaf6; }
.segment-editor-row.active { background: #eef6f3; }
.manual-segment-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; margin: 0.55rem 0; }
.playback-plan { margin: 0.6rem 0 0; padding-left: 1.2rem; }
.playback-plan li { margin: 0.2rem 0; }
.review-workspace { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 1rem; align-items: start; margin-top: 0.85rem; }
.review-main { min-width: 0; }
.review-main > .panel:first-child, .review-main > h2:first-child { margin-top: 0; }
.review-sidebar { position: sticky; top: 1rem; display: grid; gap: 0.7rem; }
.sidebar-panel { margin: 0; padding: 0.85rem; }
.sidebar-panel h2 { margin: 0 0 0.55rem; font-size: 1.05rem; }
.sidebar-field { display: grid; gap: 0.2rem; margin-bottom: 0.65rem; }
.sidebar-field > label { font-size: 0.85rem; font-weight: 700; }
.combobox { position: relative; }
.combobox-control { display: flex; align-items: stretch; gap: 0.25rem; }
.combobox-input { min-width: 0; padding: 0.42rem 0.5rem; font-size: 0.92rem; }
.combobox-toggle { background: var(--panel); color: var(--accent); border: 1px solid #bfb7a8; padding: 0.35rem 0.5rem; min-width: 2rem; }
.combobox-list { position: absolute; z-index: 40; left: 0; right: 0; top: calc(100% + 2px); max-height: 240px; overflow-y: auto; background: #fff; border: 1px solid #bfb7a8; border-radius: 6px; box-shadow: 0 6px 20px rgba(0, 0, 0, 0.16); padding: 0.1rem; }
.combobox-list[hidden] { display: none; }
.combobox-option { display: flex; align-items: stretch; gap: 0.1rem; width: 100%; border-radius: 4px; }
.combobox-option:hover, .combobox-option.active { background: #eaf2ef; }
.combobox-option-main { flex: 1; min-width: 0; text-align: left; background: transparent; color: var(--ink); border: 0; border-radius: 4px; padding: 0.22rem 0.35rem; font-size: 0.8rem; line-height: 1.15; font-weight: 500; cursor: pointer; }
.combobox-pin { background: transparent; color: var(--muted); border: 0; border-radius: 4px; padding: 0.12rem 0.28rem; min-width: 1.35rem; font-size: 0.82rem; line-height: 1.15; cursor: pointer; }
.combobox-pin[aria-pressed="true"] { color: #a56a00; }
.combobox-option .combobox-meta { display: block; color: var(--muted); font-size: 0.66rem; line-height: 1.1; font-weight: 400; margin-top: 0; }
.combobox-empty { padding: 0.25rem 0.35rem; color: var(--muted); font-size: 0.78rem; }
.picker-hint { color: var(--muted); font-size: 0.86rem; }
.candidate-box { border: 1px solid var(--line); border-radius: 8px; padding: 0.5rem; margin: 0.55rem 0; max-height: 230px; overflow-y: auto; }
.candidate-box legend { font-weight: 700; padding: 0 0.3rem; font-size: 0.86rem; }
.candidate-option { display: flex; gap: 0.5rem; align-items: flex-start; padding: 0.35rem; border-radius: 6px; border: 1px solid transparent; font-size: 0.9rem; }
.candidate-option:hover { background: #f7f3ea; }
.candidate-option input { margin-top: 0.25rem; }
.candidate-meta { display: block; color: var(--muted); font-size: 0.82rem; }
.candidate-status { color: var(--muted); font-size: 0.88rem; min-height: 1.3rem; }
.sidebar-details { margin-top: 0.55rem; border-top: 1px solid var(--line); padding-top: 0.55rem; }
.sidebar-details summary { cursor: pointer; font-weight: 650; font-size: 0.9rem; }
.sidebar-details .sidebar-field { margin-top: 0.55rem; }
.sidebar-details .quality-grid { gap: 0.35rem 0.65rem; font-size: 0.86rem; }
.sidebar-details textarea { min-height: 4rem; }
.quality-grid { display: flex; gap: 0.75rem 1.15rem; flex-wrap: wrap; }
.quality-grid label { display: inline-flex; gap: 0.35rem; align-items: center; }
.cast-stats { display: flex; gap: 0.65rem; flex-wrap: wrap; margin: 0.7rem 0; }
.disabled-button { opacity: 0.55; pointer-events: none; }
.upload-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 0.85rem; }
.upload-grid .panel { margin: 0; }
.file-list { margin: 0.5rem 0 0; padding-left: 1.2rem; }
.file-list li { margin: 0.2rem 0; }
.order-input { width: 4.5rem; }
.section-checks { display: grid; gap: 0.4rem; margin: 0.5rem 0; }
.section-check { display: grid; grid-template-columns: auto 1fr; gap: 0.45rem; align-items: start; padding: 0.35rem 0.45rem; border: 1px solid var(--line); border-radius: 7px; background: #fff; }
.section-check input { margin-top: 0.25rem; }
.section-check .meta { color: var(--muted); font-size: 0.84rem; }
.group-box { border: 1px solid var(--line); border-radius: 9px; padding: 0.7rem; margin: 0.6rem 0; background: #fffdf8; }
.group-box.selected { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
.progress-track { width: 100%; height: 14px; border-radius: 999px; background: #e6dfd2; overflow: hidden; margin: 0.6rem 0; }
.progress-bar { height: 100%; background: var(--accent); transition: width 0.3s ease; }
.progress-bar.indeterminate { width: 35% !important; background: repeating-linear-gradient(120deg, var(--accent), var(--accent) 10px, #3d7f73 10px, #3d7f73 20px); animation: prep-indeterminate 1.2s linear infinite; }
@keyframes prep-indeterminate { from { transform: translateX(-100%); } to { transform: translateX(320%); } }
.summary-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 0.65rem; margin: 0.8rem 0; }
.summary-cards .stat { padding: 0.65rem; }
.summary-cards .value { font-size: 1.35rem; }
@media (max-width: 900px) {
  .review-workspace { grid-template-columns: 1fr; }
  .review-sidebar { position: static; }
}
@media (max-width: 700px) {
  table { display: block; overflow-x: auto; }
  main { padding: 0.8rem; }
}
"""


def _page(
    title: str,
    body: str,
    *,
    notice: str | None = None,
    error: str | None = None,
) -> bytes:
    banner = ""
    if notice:
        banner += f'<div class="notice">{_esc(notice)}</div>'
    if error:
        banner += f'<div class="error">{_esc(error)}</div>'
    document = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_esc(title)} · Actor Voice Annotation</title>
  <style>{_STYLE}</style>
</head>
<body>
  <header class="top">
    <div class="wrap">
      <a class="brand" href="/library">Actor Voice Annotation</a>
      <a href="/library">Библиотека</a>
      <a href="/prepare">Подготовка</a>
      <a href="/review">Разметка</a>
      <a href="/queue">Очередь</a>
      <a href="/cast">Каст</a>
      <a href="/import">Импорт</a>
    </div>
  </header>
  <main>
    {banner}
    {body}
  </main>
</body>
</html>
"""
    return document.encode("utf-8")


def _model_label(model: Any) -> str | None:
    if not isinstance(model, dict):
        return None
    selector = model.get("selector") or model.get("repo_id")
    repo_id = model.get("repo_id")
    revision = model.get("resolved_revision") or model.get("requested_revision")
    parts = [str(selector)] if selector else []
    if repo_id and str(repo_id) != str(selector):
        parts.append(str(repo_id))
    if revision:
        revision_text = str(revision)
        if len(revision_text) > 12:
            revision_text = revision_text[:12] + "…"
        parts.append(revision_text)
    return " · ".join(parts) or None


def _alignment_metadata_summary(metadata: Any) -> str:
    if not isinstance(metadata, dict):
        return "—"
    labels: list[str] = []

    asr_inputs = metadata.get("asr_inputs")
    if isinstance(asr_inputs, list):
        input_count = 0
        for asr_input in asr_inputs:
            if not isinstance(asr_input, dict):
                continue
            input_count += 1
            documents = asr_input.get("documents")
            if isinstance(documents, list):
                for document in documents:
                    if isinstance(document, dict):
                        label = _model_label(document.get("model"))
                        if label and label not in labels:
                            labels.append(label)
        if input_count and not labels:
            labels.append(f"ASR inputs: {input_count}")

    matching_runs = metadata.get("matching_runs")
    if not labels and isinstance(matching_runs, list):
        for run in matching_runs:
            if not isinstance(run, dict):
                continue
            asr_input = run.get("asr_input")
            if isinstance(asr_input, dict):
                label = _model_label(asr_input.get("model"))
                if label and label not in labels:
                    labels.append(label)

    if not labels and isinstance(metadata.get("data"), dict):
        nested = metadata["data"]
        nested_asr = nested.get("asr_inputs")
        if isinstance(nested_asr, list):
            for asr_input in nested_asr:
                if not isinstance(asr_input, dict):
                    continue
                for document in asr_input.get("documents") or []:
                    if isinstance(document, dict):
                        label = _model_label(document.get("model"))
                        if label and label not in labels:
                            labels.append(label)

    if labels:
        return "<br>".join(_esc(label) for label in labels)
    metadata_format = metadata.get("format")
    return _esc(metadata_format) if metadata_format else "—"


def _render_library(library: AnnotationLibrary, notice: str | None = None) -> bytes:
    summary = library.summary()
    counts = summary["counts"]
    volume_rows = []
    for volume in summary["volumes"]:
        recordings = ", ".join(volume["recordings"]) or "—"
        volume_rows.append(
            "<tr>"
            f"<td>{_esc(volume['display_number'])}</td>"
            f"<td><a href=\"/queue?volume_id={quote(volume['volume_id'])}\" class=\"mono\">{_esc(volume['volume_id'])}</a>"
            f"<div>{_esc(volume['title'])}</div></td>"
            f"<td>{_esc(volume['targets'])}</td>"
            f"<td>{_esc(volume['queue_items'])}</td>"
            f"<td>{_esc(volume['reviewed'])}</td>"
            f"<td>{_esc(recordings)}</td>"
            "</tr>"
        )
    volumes_table = (
        "<table><thead><tr><th>Том</th><th>ID / название</th><th>Целей</th>"
        "<th>В очереди</th><th>Проверено</th><th>Записи</th></tr></thead><tbody>"
        + "".join(volume_rows)
        + "</tbody></table>"
        if volume_rows
        else '<p class="muted">Библиотека пока пуста. Начните с импорта существующего выравнивания.</p>'
    )

    recording_rows = []
    for recording in summary["recordings"]:
        parts = recording["parts"]
        part_lines = "<br>".join(
            f"<span class=\"mono\">{_esc(part['file_name'])}</span> "
            f"({_format_seconds(part.get('duration_seconds'))}, {_esc(part.get('availability'))})"
            for part in parts
        ) or "—"
        sections = ", ".join(recording["section_ids"]) or "—"
        recording_rows.append(
            "<tr>"
            f"<td><span class=\"mono\">{_esc(recording['recording_id'])}</span>"
            f"<div>{_esc(recording['title'])}</div></td>"
            f"<td><span class=\"mono\">{_esc(recording['volume_id'])}</span></td>"
            f"<td>{_esc(sections)}</td>"
            f"<td>{part_lines}</td>"
            f"<td><a href=\"/queue?recording_id={quote(recording['recording_id'])}\">{_esc(recording['queue_items'])}</a></td>"
            "</tr>"
        )
    recordings_table = (
        "<table><thead><tr><th>Запись</th><th>Том</th><th>Разделы</th><th>Аудиочасти</th>"
        "<th>Очередь</th></tr></thead><tbody>"
        + "".join(recording_rows)
        + "</tbody></table>"
        if recording_rows
        else '<p class="muted">Записей пока нет.</p>'
    )

    run_rows = []
    for run in summary["alignment_runs"]:
        run_counts = run["summary"]
        reasons = ", ".join(
            f"{reason}: {count}"
            for reason, count in sorted(run_counts.get("not_found_reasons", {}).items())
        ) or "—"
        run_rows.append(
            "<tr>"
            f"<td class=\"mono\">{_esc(run['alignment_run_id'])}</td>"
            f"<td>{_esc(run['recording_id'])}</td>"
            f"<td>{_esc(', '.join(run['selected_sections']) or '—')}</td>"
            f"<td>{_alignment_metadata_summary(run.get('alignment_metadata'))}</td>"
            f"<td>{_esc(run_counts.get('found', 0))}</td>"
            f"<td>{_esc(run_counts.get('not_found', 0))}<div class=\"muted\">{_esc(reasons)}</div></td>"
            f"<td>{_esc(run['import_count'])}</td>"
            "</tr>"
        )
    runs_table = (
        "<table><thead><tr><th>Запуск</th><th>Запись</th><th>Разделы</th><th>Модель / метаданные</th>"
        "<th>Found</th><th>Not found</th><th>Импортов</th></tr></thead><tbody>"
        + "".join(run_rows)
        + "</tbody></table>"
        if run_rows
        else '<p class="muted">Импортированных выравниваний пока нет.</p>'
    )

    body = f"""
<h1>Локальная библиотека разметки</h1>
<p class="muted">Рабочий каталог: <span class="mono">{_esc(summary['workspace'])}</span> ·
манифесты: <span class="mono">{_esc(summary['manifests_dir'])}</span></p>
<p><a class="button" href="/review">Продолжить разметку</a>
<a class="button secondary" href="/prepare">Подготовка записи</a>
<a class="button secondary" href="/import">Импортировать выравнивание</a>
<a class="button secondary" href="/cast">Справочник каста</a>
<a class="button secondary" href="/queue">Открыть очередь</a></p>
<div class="grid">
  <div class="stat"><div class="value">{_esc(counts['queue_items'])}</div><div class="label">В активной очереди</div></div>
  <div class="stat"><div class="value">{_esc(counts['active_reviewed'])}</div><div class="label">Проверено в очереди</div></div>
  <div class="stat"><div class="value">{_esc(counts['not_found'])}</div><div class="label">Not found в текущей версии</div></div>
  <div class="stat"><div class="value">{_esc(counts.get('manual_linked', 0))}</div><div class="label">Ручных привязок</div></div>
  <div class="stat"><div class="value">{_esc(counts.get('needs_manual', 0))}</div><div class="label">Ждут ручной привязки</div></div>
  <div class="stat"><div class="value">{_esc(counts['trimmed'])}</div><div class="label">С обрезанным краем</div></div>
  <div class="stat"><div class="value">{_esc(counts['cross_file'])}</div><div class="label">Через стык файлов</div></div>
  <div class="stat"><div class="value">{_esc(counts['proposal_changed'])}</div><div class="label">Изменённых предложений</div></div>
  <div class="stat"><div class="value">{_esc(counts['actors'])}</div><div class="label">Актёров в касте</div></div>
  <div class="stat"><div class="value">{_esc(counts['cast_credits'])}</div><div class="label">Кредитов каста</div></div>
  <div class="stat"><div class="value">{_esc(counts['roles'])}</div><div class="label">Ролей в справочнике</div></div>
</div>
<h2>Тома</h2>
{volumes_table}
<h2>Записи</h2>
{recordings_table}
<h2>Последние импорты выравнивания</h2>
{runs_table}
"""
    return _page("Библиотека", body, notice=notice)


def _render_cast(
    library: AnnotationLibrary,
    query: dict[str, str],
    *,
    notice: str | None = None,
    error: str | None = None,
    csv_path: str | None = None,
) -> bytes:
    directory = library.cast_summary()
    search_query = (query.get("q") or "").strip()
    credits = library.search_cast_credits(query=search_query, limit=200)
    actors = library.list_actors(query=search_query, limit=60)
    roles = library.list_roles(limit=200)

    snapshot_html = '<p class="warning">Каст ещё не импортирован. Укажите путь к локальному cast_credits.csv ниже.</p>'
    if directory["snapshots"]:
        rows = []
        for snapshot in directory["snapshots"][:10]:
            rows.append(
                "<tr>"
                f"<td class=\"mono\">{_esc(snapshot['cast_snapshot_id'])}</td>"
                f"<td class=\"mono\">{_esc(snapshot['source_path'])}</td>"
                f"<td class=\"mono\">{_esc(snapshot['source_sha256'][:16])}…</td>"
                f"<td>{_esc(snapshot['row_count'])}</td>"
                f"<td>{_esc(snapshot['import_count'])}</td>"
                f"<td class=\"mono\">{_esc(snapshot['last_imported_at'])}</td>"
                "</tr>"
            )
        snapshot_html = (
            "<table><thead><tr><th>Снимок</th><th>Источник</th><th>SHA-256</th>"
            "<th>Строк</th><th>Импортов</th><th>Последний импорт</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )

    credit_rows = []
    for credit in credits:
        raw_item = credit["raw_item"]
        credit_rows.append(
            "<tr>"
            f"<td><strong>{_esc(credit['actor_name'])}</strong>"
            f"<div class=\"muted mono\">{_esc(credit['actor_id'])}</div></td>"
            f"<td>{_esc(credit['clean_label'])}"
            f"<div class=\"muted mono\">{_esc(credit['matching_key'])}</div></td>"
            f"<td class=\"mono\">{_esc(raw_item)}</td>"
            f"<td>{_esc(credit['provenance'])}"
            f"<div class=\"muted mono\">{_esc(credit['cast_credit_id'])}</div></td>"
            "</tr>"
        )
    credits_table = (
        "<table><thead><tr><th>Актёр</th><th>Роль / метка</th><th>Исходная запись</th>"
        "<th>Провенанс</th></tr></thead><tbody>"
        + "".join(credit_rows)
        + "</tbody></table>"
        if credit_rows
        else '<p class="muted">Записей каста по этому запросу нет.</p>'
    )

    actor_rows = []
    for actor in actors:
        actor_rows.append(
            "<tr>"
            f"<td>{_esc(actor['display_name'])}</td>"
            f"<td class=\"mono\">{_esc(actor['actor_id'])}</td>"
            f"<td>{_esc(actor['credit_count'])}</td>"
            "</tr>"
        )
    actors_table = (
        "<table><thead><tr><th>Актёр</th><th>ID</th><th>Кредитов</th></tr></thead><tbody>"
        + "".join(actor_rows)
        + "</tbody></table>"
        if actor_rows
        else '<p class="muted">Актёров не найдено.</p>'
    )

    role_rows = []
    for role in roles:
        role_rows.append(
            "<tr>"
            f"<td>{_esc(role['display_name'])}"
            f"<div class=\"muted mono\">{_esc(role['role_id'])}</div></td>"
            f"<td>{_esc(role['origin'])}</td>"
            "</tr>"
        )
    roles_table = (
        "<table><thead><tr><th>Роль</th><th>Источник</th></tr></thead><tbody>"
        + "".join(role_rows)
        + "</tbody></table>"
        if role_rows
        else '<p class="muted">Сохранённых ролей пока нет: роль создаётся на экране разметки.</p>'
    )

    path_value = csv_path if csv_path is not None else "data/cast/cast_credits.csv"
    body = f"""
<h1>Справочник каста</h1>
<p class="muted">Импорт локального <span class="mono">cast_credits.csv</span> сохраняет лист, строку, позицию и исходную запись.
Повторный импорт того же снимка сохраняет ID кредитов, актёров, ролей и уже выставленные метки.</p>
<div class="cast-stats">
  {_badge(f"снимков: {len(directory['snapshots'])}", 'info')}
  {_badge(f"актёров: {directory['actors']}", 'neutral')}
  {_badge(f"активных кредитов: {directory['credits_active']}", 'neutral')}
  {_badge(f"меток ролей: {directory['role_labels']}", 'neutral')}
</div>
<div class="panel">
  <h2>Импорт каста</h2>
  <form class="stack" method="post" action="/cast/import">
    <div class="field">
      <label for="cast-csv-path">Путь к cast_credits.csv</label>
      <input id="cast-csv-path" type="text" name="csv_path" required value="{_esc(path_value)}">
    </div>
    <div><button type="submit">Импортировать каст</button></div>
  </form>
  {snapshot_html}
</div>
<h2>Поиск по кредитам</h2>
<form class="panel filters" method="get" action="/cast">
  <div class="field">
    <label for="cast-query">Актёр, роль или исходная запись</label>
    <input id="cast-query" type="text" name="q" value="{_esc(search_query)}" placeholder="например: староста">
  </div>
  <div><button type="submit">Найти</button></div>
</form>
<p class="muted">Показано кредитов: {len(credits)}. Поиск охватывает имя актёра, роль, matching key и исходную запись.</p>
{credits_table}
<h2>Актёры</h2>
{actors_table}
<h2>Сохранённые роли и области действия</h2>
{roles_table}
"""
    return _page("Каст", body, notice=notice, error=error)


def _render_import_form(
    values: dict[str, Any] | None = None,
    error: str | None = None,
) -> bytes:
    values = values or {}
    body = f"""
<h1>Импорт существующего выравнивания</h1>
<p class="muted">Укажите явные ID тома и записи. Для повторного импорта используйте те же ID и изменённый файл выравнивания.</p>
<form class="panel stack" method="post" action="/import">
  <div class="two-col">
    <div class="field">
      <label for="volume_id">Volume ID</label>
      <input id="volume_id" name="volume_id" type="text" required value="{_esc(values.get('volume_id', 'vol-1'))}" placeholder="vol-1">
    </div>
    <div class="field">
      <label for="volume_number">Номер тома</label>
      <input id="volume_number" name="volume_number" type="number" min="1" required value="{_esc(values.get('volume_number', '1'))}">
    </div>
    <div class="field">
      <label for="volume_title">Название тома</label>
      <input id="volume_title" name="volume_title" type="text" value="{_esc(values.get('volume_title', 'Паргоронские байки. Том 1'))}">
    </div>
  </div>
  <div class="two-col">
    <div class="field">
      <label for="recording_id">Recording ID</label>
      <input id="recording_id" name="recording_id" type="text" required value="{_esc(values.get('recording_id', 'rec-great-hunt-2-1'))}" placeholder="rec-great-hunt-2-1">
    </div>
    <div class="field">
      <label for="recording_title">Название записи</label>
      <input id="recording_title" name="recording_title" type="text" value="{_esc(values.get('recording_title', 'Великая охота — часть 2-1'))}">
    </div>
  </div>
  <div class="field">
    <label for="fb2_jsonl">FB2 JSONL</label>
    <input id="fb2_jsonl" name="fb2_jsonl" type="text" required value="{_esc(values.get('fb2_jsonl', 'data/pilot/text/fb2_records.jsonl'))}">
  </div>
  <div class="field">
    <label for="alignment_jsonl">Файлы align JSONL (по одному пути на строку)</label>
    <textarea id="alignment_jsonl" name="alignment_jsonl" required placeholder="data/pilot/alignment/2-1__240.000-390.000s__base__sec-0004.jsonl">{_esc(values.get('alignment_jsonl', 'data/pilot/alignment/2-1__240.000-390.000s__base__sec-0004.jsonl'))}</textarea>
  </div>
  <div class="field">
    <label for="alignment_metadata">Метаданные align (необязательно, по одному пути на строку)</label>
    <textarea id="alignment_metadata" name="alignment_metadata" placeholder="Если пусто, приложение ищет &lt;align&gt;.metadata.json, затем summary.json">{_esc(values.get('alignment_metadata', ''))}</textarea>
  </div>
  <div class="two-col">
    <div class="field">
      <label for="recording_sections">Разделы записи (необязательно, через запятую)</label>
      <input id="recording_sections" name="recording_sections" type="text" value="{_esc(values.get('recording_sections', 'sec-0004'))}" placeholder="sec-0004">
      <span class="muted">Если пусто, разделы определяются по строкам выравнивания.</span>
    </div>
    <div class="field">
      <label for="audio_parts">Аудиочасти (необязательно, по одному пути на строку)</label>
      <textarea id="audio_parts" name="audio_parts" placeholder="Порядок можно задать явно; иначе берётся из выравнивания">{_esc(values.get('audio_parts', ''))}</textarea>
    </div>
  </div>
  <div><button type="submit">Импортировать</button></div>
</form>
"""
    return _page("Импорт", body, error=error)


def _safe_upload_filename(value: str) -> str:
    normalized = str(value).replace("\\", "/")
    name = Path(normalized).name
    name = "".join(
        character
        for character in name
        if character >= " " and character != "\x7f"
    ).strip()
    if not name or name in (".", ".."):
        name = "upload.bin"
    if len(name) > 180:
        suffix = Path(name).suffix[:20]
        name = name[: 180 - len(suffix)] + suffix
    return name


def _middle_ellipsis_filename(value: Any, max_length: int = 28) -> str:
    """Keep the filename start, extension, and tail while hiding the middle."""
    raw = str(value or "").replace("\\", "/")
    name = Path(raw).name if "/" in raw else raw
    if not name:
        return ""
    if len(name) <= max_length:
        return name
    suffix = Path(name).suffix
    if len(suffix) >= max_length - 2:
        suffix = ""
    stem = name[: -len(suffix)] if suffix else name
    available = max_length - len(suffix) - 1
    if available < 3:
        return name[: max(1, max_length - 1)] + "…"
    left = (available + 1) // 2
    right = available - left
    if right > 0:
        return stem[:left] + "…" + stem[-right:] + suffix
    return stem[:available] + "…" + suffix


def _load_audio_batch(library: AnnotationLibrary, batch_id: str) -> dict[str, Any]:
    batch_id = validate_identifier(batch_id, "batch_id")
    path = library.workspace / "uploads" / "audio" / "batches" / f"{batch_id}.json"
    if not path.is_file():
        raise AnnotationNotFoundError(f"audio upload batch not found: {batch_id}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnnotationError(f"cannot read audio upload batch {batch_id}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
        raise AnnotationError(f"audio upload batch is invalid: {batch_id}")
    return payload


def _list_audio_batches(
    library: AnnotationLibrary,
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    directory = library.workspace / "uploads" / "audio" / "batches"
    if not directory.is_dir():
        return []
    paths = sorted(
        directory.glob("*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:limit]
    batches: list[dict[str, Any]] = []
    for path in paths:
        try:
            batches.append(_load_audio_batch(library, path.stem))
        except AnnotationError:
            continue
    batches.sort(key=lambda batch: str(batch.get("created_at") or ""), reverse=True)
    return batches


def _find_batch_for_run(
    library: AnnotationLibrary,
    run: dict[str, Any],
) -> dict[str, Any] | None:
    run_hashes = {
        str(part.get("content_sha256"))
        for part in run.get("parts", [])
        if part.get("content_sha256")
    }
    if not run_hashes:
        return None
    for batch in _list_audio_batches(library, limit=200):
        if str(batch.get("volume_id") or "") != str(run.get("volume_id") or ""):
            continue
        batch_hashes = {
            str(item.get("content_sha256"))
            for item in batch.get("files", [])
            if item.get("content_sha256")
        }
        if run_hashes.issubset(batch_hashes):
            return batch
    return None


def _suggest_section_ids_for_group(
    sections: list[dict[str, Any]],
    leading_number: int | None,
) -> list[str]:
    if leading_number is None:
        return []
    by_ordinal = {int(section["section_ordinal"]): section for section in sections}
    chosen: set[str] = set()
    if leading_number == 1:
        chosen.update(
            section["section_id"]
            for section in sections
            if section.get("section_kind") == "prologue"
        )
    story_ordinal = 2 * leading_number
    if story_ordinal in by_ordinal:
        chosen.add(by_ordinal[story_ordinal]["section_id"])
    following = by_ordinal.get(story_ordinal + 1)
    if following is not None and following.get("section_kind") == "interlude":
        chosen.add(following["section_id"])
    return [
        section["section_id"]
        for section in sorted(sections, key=lambda item: item["section_ordinal"])
        if section["section_id"] in chosen
    ]


def _render_preparation(
    library: AnnotationLibrary,
    query: dict[str, str],
    *,
    values: dict[str, Any] | None = None,
    error: str | None = None,
    notice: str | None = None,
) -> bytes:
    values = dict(values or {})
    summary = library.summary()
    volumes = summary["volumes"]
    all_sections = library.list_sections()
    selected_volume_id = values.get("volume_id") or query.get("volume_id") or ""
    if not selected_volume_id and volumes:
        selected_volume_id = volumes[0]["volume_id"]
    selected_volume = next(
        (volume for volume in volumes if volume["volume_id"] == selected_volume_id),
        None,
    )
    if selected_volume is None and selected_volume_id:
        selected_volume_id = ""
    sections = [
        section
        for section in all_sections
        if not selected_volume_id or section["volume_id"] == selected_volume_id
    ]
    if selected_volume is None and sections:
        selected_volume_id = sections[0]["volume_id"]
        selected_volume = next(
            (volume for volume in volumes if volume["volume_id"] == selected_volume_id),
            None,
        )
        sections = [section for section in all_sections if section["volume_id"] == selected_volume_id]

    default_volume_number = (
        selected_volume["display_number"] if selected_volume is not None else 1
    )
    volume_number_value = str(
        values.get("volume_number") or query.get("volume_number") or default_volume_number
    )
    volume_options = "".join(
        f'<option value="{number}"'
        f'{" selected" if str(number) == volume_number_value else ""}>{number}</option>'
        for number in range(1, 7)
    )
    existing_volume_options = "".join(
        f'<option value="{_esc(volume["volume_id"])}"'
        f'{" selected" if volume["volume_id"] == selected_volume_id else ""}>'
        f'{_esc(volume["display_number"])} · {_esc(volume["title"])}</option>'
        for volume in volumes
    )
    volume_rows = "".join(
        "<tr>"
        f"<td>{_esc(volume['display_number'])}</td>"
        f'<td class="mono"><a href="/prepare?volume_id={quote(volume["volume_id"])}">{_esc(volume["volume_id"])}</a></td>'
        f"<td>{_esc(volume['title'])}</td>"
        f"<td>{_esc(volume['targets'])}</td>"
        "</tr>"
        for volume in volumes
    )
    volumes_table = (
        "<table><thead><tr><th>№</th><th>Volume ID</th><th>Название</th><th>Целей</th></tr></thead>"
        f"<tbody>{volume_rows}</tbody></table>"
        if volume_rows
        else '<p class="muted">Тома ещё не загружены.</p>'
    )
    section_rows = "".join(
        "<tr>"
        f"<td>{_esc(section['section_ordinal'])}</td>"
        f"<td class=\"mono\">{_esc(section['section_id'])}</td>"
        f"<td>{_esc(section['section_kind'] or '—')}</td>"
        f"<td>{_esc(section['title'] or '—')}</td>"
        f"<td>{_esc(section['paragraph_count'])}</td>"
        f"<td>{_esc(section['target_count'])}</td>"
        f"<td class=\"mono muted\">{_esc(section['text_revision'])}</td>"
        "</tr>"
        for section in sections
    )
    sections_table = (
        "<table><thead><tr><th>Ordinal</th><th>Section ID</th><th>Тип</th><th>Название</th>"
        "<th>Абзацев</th><th>Целей</th><th>Текст</th></tr></thead>"
        f"<tbody>{section_rows}</tbody></table>"
        if section_rows
        else '<p class="muted">У выбранного тома пока нет разделов. Загрузите FB2 или ZIP выше.</p>'
    )

    runs = library.list_preparation_runs(limit=20)
    run_rows = "".join(
        "<tr>"
        f'<td class="mono"><a href="/prepare/runs/{quote(run["run_id"])}">{_esc(run["run_id"])}</a></td>'
        f"<td>{_esc(run['recording_title'])}</td>"
        f"<td>{_esc(run['volume_number'])}</td>"
        f"<td>{_esc(', '.join(run['selected_section_ids']) or '—')}</td>"
        f"<td>{_badge(run['status'], 'ok' if run['status'] == 'completed' else ('bad' if run['status'] == 'failed' else 'info'))}"
        f"<div class=\"muted\">{_esc(run['stage'])}</div></td>"
        f"<td class=\"mono\">{_esc(run['updated_at'])}</td>"
        "</tr>"
        for run in runs
    )
    runs_table = (
        "<table><thead><tr><th>Run</th><th>Запись</th><th>Том</th><th>Разделы</th>"
        "<th>Статус</th><th>Обновлён</th></tr></thead>"
        f"<tbody>{run_rows}</tbody></table>"
        if run_rows
        else '<p class="muted">Запусков подготовки пока нет.</p>'
    )

    run_by_part_signature: dict[tuple[str, ...], dict[str, Any]] = {}
    for run in library.list_preparation_runs(limit=200):
        signature = tuple(
            sorted(
                str(part.get("content_sha256") or part.get("file_name") or "")
                for part in run.get("parts", [])
            )
        )
        run_by_part_signature.setdefault(signature, run)
    volume_by_id = {volume["volume_id"]: volume for volume in volumes}
    uploaded_group_rows: list[str] = []
    for batch in _list_audio_batches(library, limit=50):
        batch_volume_id = str(batch.get("volume_id") or "")
        batch_volume = volume_by_id.get(batch_volume_id)
        try:
            batch_groups = suggest_audio_groups(
                [str(item["path"]) for item in batch.get("files", [])]
            )["groups"]
        except AnnotationError as exc:
            uploaded_group_rows.append(
                "<tr>"
                f"<td>{_esc(batch_volume['display_number'] if batch_volume else batch_volume_id)}</td>"
                f"<td class=\"mono\">{_esc(batch.get('batch_id'))}</td>"
                f'<td colspan="3"><span class="warning">Не удалось прочитать группу MP3: {_esc(exc)}</span></td>'
                "</tr>"
            )
            continue
        hashes_by_path = {
            str(item.get("path")): str(item.get("content_sha256") or item.get("file_name") or "")
            for item in batch.get("files", [])
        }
        for group_index, group in enumerate(batch_groups):
            signature = tuple(
                sorted(
                    hashes_by_path.get(str(part.get("path")), part.get("file_name", ""))
                    for part in group["parts"]
                )
            )
            matching_run = run_by_part_signature.get(signature)
            configure_url = "/prepare?" + urlencode(
                {
                    "volume_id": batch_volume_id,
                    "batch": batch.get("batch_id") or "",
                    "selected_group": str(group_index),
                }
            )
            actions = (
                f'<a class="button secondary" href="{_esc(configure_url)}">'
                "Настроить группу</a>"
            )
            if matching_run is not None:
                actions += (
                    f' <a class="button" href="/prepare/runs/{quote(matching_run["run_id"])}">'
                    f'Открыть запуск ({_esc(matching_run["status"])})</a>'
                )
            uploaded_group_rows.append(
                "<tr>"
                f"<td>{_esc(batch_volume['display_number'] if batch_volume else batch_volume_id or '—')}</td>"
                f"<td class=\"mono\">{_esc(batch.get('created_at') or '—')}"
                f'<div class="muted">{_esc(batch.get("batch_id") or "")}</div></td>'
                f"<td><strong>{_esc(group['label'])}</strong></td>"
                f'<td class="mono">{_esc(", ".join(part["file_name"] for part in group["parts"]))}</td>'
                f"<td>{actions}</td>"
                "</tr>"
            )
    uploaded_groups_table = (
        "<table><thead><tr><th>Том</th><th>Загрузка</th><th>Группа</th><th>Части</th><th>Действие</th></tr></thead>"
        f"<tbody>{''.join(uploaded_group_rows)}</tbody></table>"
        if uploaded_group_rows
        else '<p class="muted">Загруженных MP3 пока нет.</p>'
    )

    confirmation_html = ""
    batch_id = query.get("batch") or values.get("batch_id") or ""
    if batch_id:
        try:
            batch = _load_audio_batch(library, batch_id)
            batch_volume_id = str(batch.get("volume_id") or "")
            if batch_volume_id and batch_volume_id != selected_volume_id:
                selected_volume_id = batch_volume_id
                selected_volume = next(
                    (
                        volume
                        for volume in volumes
                        if volume["volume_id"] == selected_volume_id
                    ),
                    None,
                )
                sections = [
                    section
                    for section in all_sections
                    if section["volume_id"] == selected_volume_id
                ]
            batch_paths = [str(item["path"]) for item in batch["files"]]
            suggestion = suggest_audio_groups(batch_paths)
            groups = suggestion["groups"]
        except AnnotationError as exc:
            confirmation_html = (
                f'<div class="error">Не удалось открыть загруженный набор MP3: {_esc(exc)}</div>'
            )
            groups = []
        if groups:
            selected_group_raw = (
                str(values.get("selected_group") or "0")
                if "selected_group" in values
                else str(query.get("selected_group") or "0")
            )
            try:
                selected_group_index = int(selected_group_raw)
            except ValueError:
                selected_group_index = 0
            selected_group_index = max(0, min(selected_group_index, len(groups) - 1))
            selected_group = groups[selected_group_index]
            default_sections = values.get("section_ids")
            if default_sections is None:
                default_sections = _suggest_section_ids_for_group(
                    sections, selected_group.get("leading_number")
                )
            checked_sections = set(default_sections or [])
            group_html_parts: list[str] = []
            for group_index, group in enumerate(groups):
                group_default_id = (
                    f"rec-{group['group_key']}"
                    if group.get("group_key")
                    else "rec-1"
                )
                group_default_title = f"Запись {group['label']}"
                group_suggested_sections = _suggest_section_ids_for_group(
                    sections, group.get("leading_number")
                )
                part_rows_html: list[str] = []
                for part_index, part in enumerate(group["parts"]):
                    order_value = values.get(f"order_{group_index}_{part_index}", part_index + 1)
                    part_rows_html.append(
                        "<tr>"
                        f'<td><input class="order-input" type="number" min="1" max="{len(group["parts"])}" '
                        f'name="order_{group_index}_{part_index}" value="{_esc(order_value)}"></td>'
                        f'<td class="mono">{_esc(part["file_name"])}</td>'
                        f'<td class="mono muted">{_esc(selected_group["label"]) if group_index == selected_group_index else _esc(group["label"])}</td>'
                        "</tr>"
                    )
                checked = " checked" if group_index == selected_group_index else ""
                group_html_parts.append(
                    f'<div class="group-box{" selected" if group_index == selected_group_index else ""}">'
                    f'<label><input type="radio" name="selected_group" value="{group_index}"{checked} '
                    f'data-recording-id="{_esc(group_default_id)}" '
                    f'data-recording-title="{_esc(group_default_title)}" '
                    f'data-suggested-sections="{_esc(json.dumps(group_suggested_sections, ensure_ascii=False))}"> '
                    f'<strong>{_esc(group["label"])}</strong> '
                    f'<span class="muted">({len(group["parts"])} част.)</span></label>'
                    '<table><thead><tr><th>Порядок</th><th>Файл</th><th>Группа</th></tr></thead>'
                    f'<tbody>{"".join(part_rows_html)}</tbody></table>'
                    '</div>'
                )
            section_checks_html = "".join(
                '<label class="section-check">'
                f'<input type="checkbox" name="section_ids" value="{_esc(section["section_id"])}"'
                f'{" checked" if section["section_id"] in checked_sections else ""}>'
                '<span>'
                f'<strong>{_esc(section["section_ordinal"])} · {_esc(section["section_id"])} · {_esc(section["title"] or section["section_kind"] or "Без названия")}</strong>'
                f'<span class="meta">{_esc(section["section_kind"] or "—")} · абзацев: {_esc(section["paragraph_count"])} · целей: {_esc(section["target_count"])}</span>'
                '</span>'
                '</label>'
                for section in sorted(sections, key=lambda item: item["section_ordinal"])
            )
            recording_id_default = values.get("recording_id") or (
                f"rec-{selected_group['group_key']}"
                if selected_group.get("group_key")
                else "rec-1"
            )
            recording_title_default = values.get("recording_title") or (
                f"Запись {selected_group['label']}"
            )
            workspace_default = (library.workspace / "asr" / "cache").resolve()
            model_cache_default = default_model_cache_dir(
                str(values.get("model_selector") or "base"),
                str(values.get("model_revision") or "main"),
                library.workspace,
            )
            confirmation_html = f"""
<div class="panel" id="confirm-recording">
  <h2>Подтверждение записи</h2>
  <p class="muted">Файлы сохранены в WSL: <span class="mono">{_esc(library.workspace)}</span>.
  Выберите одну группу, подтвердите числовой порядок частей и отметьте разделы, которые покрывает запись.
  Одна запись может включать рассказ вместе с прологом или интерлюдией.</p>
  <form class="stack" method="post" action="/prepare/confirm">
    <input type="hidden" name="batch_id" value="{_esc(batch_id)}">
    <input type="hidden" name="volume_id" value="{_esc(selected_volume_id)}">
    <div class="two-col">
      <div class="field">
        <label for="prep-recording-id">Recording ID</label>
        <input id="prep-recording-id" type="text" name="recording_id" required value="{_esc(recording_id_default)}">
      </div>
      <div class="field">
        <label for="prep-recording-title">Название записи</label>
        <input id="prep-recording-title" type="text" name="recording_title" value="{_esc(recording_title_default)}">
      </div>
    </div>
    <h3>Предложенные группы MP3</h3>
    {''.join(group_html_parts)}
    <h3>Разделы записи</h3>
    <p class="muted">Порядок разделов задаётся номером тома и section ordinal. Предлагаемая привязка основана на ведущем номере группы; проверьте её перед запуском.</p>
    <div class="section-checks">{section_checks_html}</div>
    <details class="sidebar-details">
      <summary>Параметры распознавания и кэши</summary>
      <div class="two-col">
        <div class="field"><label for="prep-model">Модель</label><select id="prep-model" name="model_selector">
          <option value="base"{" selected" if values.get("model_selector", "base") == "base" else ""}>base</option>
          <option value="small"{" selected" if values.get("model_selector") == "small" else ""}>small</option>
        </select></div>
        <div class="field"><label for="prep-model-revision">Ревизия модели</label><input id="prep-model-revision" type="text" name="model_revision" value="{_esc(values.get('model_revision', 'main'))}"></div>
        <div class="field"><label for="prep-threads">CPU threads</label><input id="prep-threads" type="number" name="cpu_threads" min="1" max="8" value="{_esc(values.get('cpu_threads', '4'))}"></div>
        <div class="field"><label for="prep-window">Окно, с</label><input id="prep-window" type="number" step="0.1" name="window_seconds" value="{_esc(values.get('window_seconds', '30'))}"></div>
        <div class="field"><label for="prep-overlap">Перекрытие, с</label><input id="prep-overlap" type="number" step="0.1" name="overlap_seconds" value="{_esc(values.get('overlap_seconds', '5'))}"></div>
        <div class="field"><label for="prep-cache-dir">ASR cache dir</label><input id="prep-cache-dir" type="text" name="cache_dir" value="{_esc(values.get('cache_dir', workspace_default))}"></div>
        <div class="field"><label for="prep-model-cache-dir">Model cache dir</label><input id="prep-model-cache-dir" type="text" name="model_cache_dir" value="{_esc(values.get('model_cache_dir', model_cache_default))}"></div>
        <div class="field"><label for="prep-model-dir">Model dir (необязательно)</label><input id="prep-model-dir" type="text" name="model_dir" value="{_esc(values.get('model_dir', ''))}"></div>
      </div>
      <label><input type="checkbox" name="allow_download" value="1"{" checked" if str(values.get('allow_download', '')).lower() in ('1','true','on','yes') else ""}> Разрешить загрузку модели при отсутствии локально</label>
    </details>
    <div><button type="submit">Создать запись и запустить</button></div>
  </form>
</div>
"""
            confirmation_html += """
<script>
(function () {
  const form = document.getElementById('confirm-recording');
  if (!form) return;
  const radios = Array.from(form.querySelectorAll('input[name="selected_group"]'));
  const idInput = document.getElementById('prep-recording-id');
  const titleInput = document.getElementById('prep-recording-title');
  const sectionInputs = Array.from(form.querySelectorAll('input[name="section_ids"]'));
  function applyGroup(radio) {
    if (idInput && radio.dataset.recordingId) idInput.value = radio.dataset.recordingId;
    if (titleInput && radio.dataset.recordingTitle) titleInput.value = radio.dataset.recordingTitle;
    let suggested = [];
    try { suggested = JSON.parse(radio.dataset.suggestedSections || '[]'); } catch (_error) {}
    const selected = new Set(suggested);
    sectionInputs.forEach(function (input) { input.checked = selected.has(input.value); });
    form.querySelectorAll('.group-box').forEach(function (box) {
      box.classList.toggle('selected', box.contains(radio));
    });
  }
  radios.forEach(function (radio) {
    radio.addEventListener('change', function () { if (radio.checked) applyGroup(radio); });
  });
})();
</script>
"""

    body = f"""
<h1>Подготовка записи</h1>
<p class="muted">Загрузка FB2/ZIP и MP3 из браузера сохраняет файлы непосредственно в WSL-каталог рабочей области.
Существующий импорт готовых JSONL остаётся на экране <a href="/import">Импорт</a>.</p>
{confirmation_html}
<div class="upload-grid">
  <div class="panel">
    <h2>1. Том FB2 или ZIP</h2>
    <form class="stack" method="post" action="/prepare/text" enctype="multipart/form-data">
      <div class="two-col">
        <div class="field"><label for="prep-volume-id">Volume ID</label><input id="prep-volume-id" type="text" name="volume_id" required value="{_esc(values.get('volume_id') or selected_volume_id or 'vol-1')}"></div>
        <div class="field"><label for="prep-volume-number">Номер тома</label><select id="prep-volume-number" name="volume_number">{volume_options}</select></div>
      </div>
      <div class="field"><label for="prep-volume-title">Название тома</label><input id="prep-volume-title" type="text" name="volume_title" value="{_esc(values.get('volume_title') or (selected_volume['title'] if selected_volume else 'Паргоронские байки. Том 1'))}"></div>
      <div class="field"><label for="prep-fb2-file">FB2 или ZIP</label><input id="prep-fb2-file" type="file" name="fb2_file" accept=".fb2,.zip,application/xml,application/zip" required></div>
      <div class="field"><label for="prep-member">Имя FB2 в ZIP (если файлов несколько)</label><input id="prep-member" type="text" name="member" value="{_esc(values.get('member', ''))}"></div>
      <div><button type="submit">Разобрать и подключить том</button></div>
    </form>
  </div>
  <div class="panel">
    <h2>2. Части MP3</h2>
    <p class="muted">Выберите сразу несколько локальных MP3: приложение сохранит их в рабочей области, сгруппирует по ведущему номеру и отсортирует численно.</p>
    <form class="stack" method="post" action="/prepare/audio" enctype="multipart/form-data">
      <div class="field"><label for="prep-audio-volume">Том</label><select id="prep-audio-volume" name="volume_id">{existing_volume_options or '<option value="">Сначала загрузите том</option>'}</select></div>
      <div class="field"><label for="prep-audio-files">Файлы MP3</label><input id="prep-audio-files" type="file" name="audio_files" accept=".mp3,audio/mpeg" multiple required></div>
      <div><button type="submit"{" disabled" if not volumes else ""}>Загрузить MP3 и предложить группы</button></div>
    </form>
  </div>
</div>
<h2>Разделы выбранного тома</h2>
{sections_table}
<h2>Загруженные MP3 и группы</h2>
{uploaded_groups_table}
<h2>Тома коллекции</h2>
{volumes_table}
<h2>Запуски подготовки</h2>
{runs_table}
"""
    return _page("Подготовка", body, notice=notice, error=error)


def _render_preparation_run(
    library: AnnotationLibrary,
    run: dict[str, Any],
    *,
    notice: str | None = None,
) -> bytes:
    status_kind = {
        "completed": "ok",
        "failed": "bad",
        "running": "info",
        "prepared": "warn",
    }.get(run["status"], "neutral")
    progress = run.get("progress") or {}
    percent = 100.0 if run["status"] == "completed" else float(progress.get("percent") or 0.0)
    percent = max(0.0, min(100.0, percent))
    progress_phase = str(progress.get("phase") or run["stage"])
    phase_label = _PREPARATION_PHASE_LABELS.get(progress_phase, progress_phase or run["stage"])
    current_part_file = str(progress.get("current_part_file") or "")
    initial_title = phase_label + (f" — {current_part_file}" if current_part_file else "")
    model_download = (
        progress.get("model_download")
        if isinstance(progress.get("model_download"), dict)
        else {}
    )
    download_total = model_download.get("bytes_total")
    download_done = model_download.get("bytes_done")
    indeterminate = progress_phase in {
        "planned",
        "source_hashing",
        "source_probing",
        "model_cache_check",
        "model_resolving",
        "model_loading",
    } or (
        progress_phase == "model_download"
        and not (
            isinstance(download_total, (int, float))
            and download_total > 0
            and isinstance(download_done, (int, float))
        )
    )
    initial_detail = ""
    if progress_phase == "model_download":
        if isinstance(download_total, (int, float)) and download_total > 0:
            initial_detail = (
                f"{_format_bytes(download_done)} / {_format_bytes(download_total)}"
            )
        elif model_download.get("items_total"):
            initial_detail = (
                f"Файлы модели: {_esc(model_download.get('items_done') or 0)} / "
                f"{_esc(model_download.get('items_total'))}"
            )
        else:
            initial_detail = str(model_download.get("description") or "Получение файлов модели")
    elif progress.get("windows_total"):
        completed = int(progress.get("windows_completed") or 0)
        total = max(1, int(progress.get("windows_total") or 1))
        initial_detail = f"Окно {min(completed + 1, total)} / {total}"
        if progress.get("cache_hits") is not None or progress.get("cache_misses") is not None:
            initial_detail += (
                f" · кэш: {progress.get('cache_hits') if progress.get('cache_hits') is not None else 0} попаданий / "
                f"{progress.get('cache_misses') if progress.get('cache_misses') is not None else 0} промахов"
            )
    elif current_part_file:
        initial_detail = (
            f"Часть {progress.get('current_part_position', '?')} / "
            f"{progress.get('parts_total', '?')} · {current_part_file}"
        )
    elif progress.get("model_cache_dir"):
        initial_detail = f"Кэш модели: {progress.get('model_cache_dir')}"
    progress_html = ""
    if run["status"] == "running":
        progress_html = f"""
<div class="panel" id="prep-progress" data-run-id="{_esc(run['run_id'])}">
  <script type="application/json" id="prep-phase-labels">{_json_for_script(_PREPARATION_PHASE_LABELS)}</script>
  <strong id="prep-progress-title">{_esc(initial_title)}</strong>
  <div class="progress-track"><div class="progress-bar{' indeterminate' if indeterminate else ''}" id="prep-progress-bar" style="width:{percent:.1f}%"></div></div>
  <div class="muted" id="prep-progress-text">{percent:.1f}%</div>
  <div class="muted mono" id="prep-progress-detail">{_esc(initial_detail)}</div>
  <noscript><meta http-equiv="refresh" content="3"></noscript>
</div>
"""
    error_html = ""
    if run.get("error"):
        error = run["error"]
        error_html = f"""
<div class="error">
  <strong>Ошибка этапа {_esc(error.get('stage') or run['stage'])}</strong>
  {f' · источник: <span class="mono">{_esc(error["source"])}</span>' if error.get('source') else ''}
  <div>{_esc(error.get('message'))}</div>
</div>
"""
    action_buttons: list[str] = []
    if run["status"] in ("failed", "prepared"):
        label = "Повторить" if run["status"] == "failed" else "Запустить"
        action_buttons.append(
            f'<form class="inline-form" method="post" action="/prepare/runs/{quote(run["run_id"])}/retry">'
            f'<button type="submit">{label}</button></form>'
        )
    if run["status"] == "completed":
        action_buttons.append(
            f'<form class="inline-form" method="post" action="/prepare/runs/{quote(run["run_id"])}/rerun-alignment">'
            '<button class="secondary" type="submit">Повторить выравнивание</button></form>'
        )
    queue_href = "/queue?" + urlencode(
        {"volume_id": run["volume_id"], "recording_id": run["recording_id"]}
    )
    review_href = "/review?" + urlencode(
        {"volume_id": run["volume_id"], "recording_id": run["recording_id"]}
    )
    batch_for_run = _find_batch_for_run(library, run)
    batch_link_html = ""
    if batch_for_run is not None:
        batch_url = "/prepare?" + urlencode(
            {
                "volume_id": run["volume_id"],
                "batch": batch_for_run.get("batch_id") or "",
            }
        )
        batch_link_html = (
            f'<a class="button secondary" href="{_esc(batch_url)}">'
            "Все группы загрузки</a>"
        )

    summary_html = '<div class="panel muted">Сводка появится после завершения выравнивания.</div>'
    if isinstance(run.get("summary"), dict):
        summary = run["summary"]
        reasons_rows = "".join(
            f"<tr><td class=\"mono\">{_esc(reason)}</td><td>{_esc(count)}</td></tr>"
            for reason, count in sorted((summary.get("not_found_reasons") or {}).items())
        )
        reasons_table = (
            "<table><thead><tr><th>Причина not_found</th><th>Целей</th></tr></thead>"
            f"<tbody>{reasons_rows}</tbody></table>"
            if reasons_rows
            else '<p class="muted">Ненайденных целей нет.</p>'
        )
        coverage_rows = "".join(
            "<tr>"
            f"<td>{_esc(item['position'])}</td>"
            f"<td class=\"mono\">{_esc(item['file_name'])}</td>"
            f"<td>{_format_seconds(item['start_sec'])} – {_format_seconds(item['end_sec'])}</td>"
            f"<td>{_format_seconds(item['duration_seconds'])}</td>"
            f"<td>{_esc(item.get('cache_hits') if item.get('cache_hits') is not None else '—')} / {_esc(item.get('cache_misses') if item.get('cache_misses') is not None else '—')}</td>"
            f"<td class=\"mono muted\">{_esc(item.get('resolved_revision') or '—')}</td>"
            "</tr>"
            for item in summary.get("asr_coverage", [])
        )
        coverage_table = (
            "<table><thead><tr><th>№</th><th>Источник</th><th>ASR coverage</th><th>Длительность</th>"
            "<th>Cache hits / misses</th><th>Ревизия модели</th></tr></thead>"
            f"<tbody>{coverage_rows}</tbody></table>"
        )
        selected_titles = ", ".join(
            f"{section['section_id']} ({section.get('title') or section.get('section_kind') or '—'})"
            for section in summary.get("selected_sections", [])
        ) or "—"
        summary_html = f"""
<div class="panel">
  <h2>Сводка выравнивания</h2>
  <p><strong>Область:</strong> выбранные разделы {_esc(selected_titles)}; ASR покрывает {_format_seconds(summary.get('total_asr_seconds', 0))} исходного аудио по {len(summary.get('asr_coverage', []))} частям.</p>
  <p class="muted">{_esc(summary.get('counts_note') or '')}</p>
  <div class="summary-cards">
    <div class="stat"><div class="value">{_esc(summary.get('found', 0))}</div><div class="label">Found</div></div>
    <div class="stat"><div class="value">{_esc(summary.get('trimmed', 0))}</div><div class="label">С обрезанным краем</div></div>
    <div class="stat"><div class="value">{_esc(summary.get('cross_file', 0))}</div><div class="label">Cross-file</div></div>
    <div class="stat"><div class="value">{_esc(summary.get('not_found', 0))}</div><div class="label">Not found</div></div>
    <div class="stat"><div class="value">{_esc(summary.get('targets', 0))}</div><div class="label">Всего целей</div></div>
  </div>
  <p class="muted">Обрезанные края: start={_esc(summary.get('start_trimmed', 0))}, end={_esc(summary.get('end_trimmed', 0))}. Partial и cross-file могут пересекаться.</p>
  <p><a class="button" href="{_esc(queue_href)}">Открыть очередь разметки</a>
  <a class="button secondary" href="{_esc(review_href)}">Перейти к разметке</a></p>
  <h3>not_found по причинам</h3>
  {reasons_table}
  <h3>ASR coverage</h3>
  {coverage_table}
</div>
"""

    selected_sections_rows = "".join(
        "<tr>"
        f"<td>{_esc(section['section_ordinal'])}</td>"
        f"<td class=\"mono\">{_esc(section['section_id'])}</td>"
        f"<td>{_esc(section['section_kind'] or '—')}</td>"
        f"<td>{_esc(section['title'] or '—')}</td>"
        "</tr>"
        for section in run["selected_sections"]
    )
    parts_rows = "".join(
        "<tr>"
        f"<td>{_esc(part['position'])}</td>"
        f"<td class=\"mono\">{_esc(part['file_name'])}</td>"
        f"<td class=\"mono muted\">{_esc(part.get('content_sha256') or '—')}</td>"
        f"<td>{_esc(part['status'])}"
        f"{f'<div class=\"muted\">{_esc(part["error_message"])}</div>' if part.get('error_message') else ''}</td>"
        f"<td>{_esc(part.get('cache_hits') if part.get('cache_hits') is not None else '—')} / {_esc(part.get('cache_misses') if part.get('cache_misses') is not None else '—')}</td>"
        "</tr>"
        for part in run["parts"]
    )
    settings_json = json.dumps(run.get("settings") or {}, ensure_ascii=False, indent=2, sort_keys=True)
    body = f"""
<p><a href="/prepare">← К подготовке</a> {batch_link_html}</p>
<h1>Запуск подготовки {_esc(run['run_id'])}</h1>
<p>{_badge(run['status'], status_kind)} {_badge(run['stage'], 'neutral')}
<span class="muted">попыток: {_esc(run['attempt_count'])} · обновлён: <span class="mono">{_esc(run['updated_at'])}</span></span></p>
{progress_html}
{error_html}
<div class="review-nav">{''.join(action_buttons)}</div>
{summary_html}
<h2>Входные данные</h2>
<dl class="meta-grid">
  <div><dt>Том</dt><dd>{_esc(run['volume_number'])} · {_esc(run['volume_title'])} <span class="mono muted">{_esc(run['volume_id'])}</span></dd></div>
  <div><dt>Запись</dt><dd>{_esc(run['recording_title'])} <span class="mono muted">{_esc(run['recording_id'])}</span></dd></div>
  <div><dt>Text revision</dt><dd class="mono">{_esc(run['text_revision'])}</dd></div>
  <div><dt>ASR coverage</dt><dd>{_format_seconds(sum((part.get('asr_coverage') or {}).get('duration_seconds', 0.0) for part in run['parts']))}</dd></div>
</dl>
<h3>Разделы записи</h3>
<table><thead><tr><th>Ordinal</th><th>Section ID</th><th>Тип</th><th>Название</th></tr></thead><tbody>{selected_sections_rows}</tbody></table>
<h3>Подтверждённый порядок MP3</h3>
<table><thead><tr><th>№</th><th>Файл</th><th>SHA-256</th><th>Статус</th><th>Cache hits / misses</th></tr></thead><tbody>{parts_rows}</tbody></table>
<details class="panel"><summary>Параметры запуска и модели</summary><pre class="mono">{_esc(settings_json)}</pre></details>
"""
    if run["status"] == "running":
        body += """
<script>
(function () {
  const box = document.getElementById('prep-progress');
  if (!box) return;
  const runId = box.dataset.runId;
  const bar = document.getElementById('prep-progress-bar');
  const text = document.getElementById('prep-progress-text');
  const title = document.getElementById('prep-progress-title');
  const detail = document.getElementById('prep-progress-detail');
  const labelsNode = document.getElementById('prep-phase-labels');
  const phaseLabels = labelsNode ? JSON.parse(labelsNode.textContent || '{}') : {};
  function formatBytes(value) {
    const size = Number(value);
    if (!Number.isFinite(size)) return '?';
    if (size >= 1073741824) return (size / 1073741824).toFixed(2) + ' ГБ';
    if (size >= 1048576) return (size / 1048576).toFixed(1) + ' МБ';
    if (size >= 1024) return Math.round(size / 1024) + ' КБ';
    return Math.round(size) + ' Б';
  }
  async function poll() {
    try {
      const response = await fetch('/api/preparation/runs/' + encodeURIComponent(runId), {cache: 'no-store'});
      if (!response.ok) return;
      const data = await response.json();
      const progress = data.progress || {};
      const phase = progress.phase || data.stage || '';
      const percent = data.status === 'completed' ? 100 : Number(progress.percent || 0);
      const label = phaseLabels[phase] || data.stage || data.status;
      const currentPart = progress.current_part_file || '';
      if (title) title.textContent = label + (currentPart ? ' — ' + currentPart : '');
      const modelDownload = progress.model_download || {};
      const indeterminate = data.status === 'running' && (
        ['planned', 'source_hashing', 'source_probing', 'model_cache_check', 'model_resolving', 'model_loading'].includes(phase) ||
        (phase === 'model_download' && !(Number(modelDownload.bytes_total) > 0 && Number.isFinite(Number(modelDownload.bytes_done))))
      );
      if (bar) {
        bar.classList.toggle('indeterminate', indeterminate);
        if (!indeterminate) bar.style.width = Math.max(0, Math.min(100, percent)).toFixed(1) + '%';
      }
      if (text) text.textContent = percent.toFixed(1) + '%';
      let detailText = '';
      if (phase === 'model_download') {
        if (Number(modelDownload.bytes_total) > 0) {
          detailText = formatBytes(modelDownload.bytes_done) + ' / ' + formatBytes(modelDownload.bytes_total);
        } else if (Number(modelDownload.items_total) > 0) {
          detailText = 'Файлы модели: ' + Number(modelDownload.items_done || 0) + ' / ' + Number(modelDownload.items_total);
        } else {
          detailText = modelDownload.description || 'Получение файлов модели';
        }
      } else if (Number(progress.windows_total) > 0) {
        const completed = Number(progress.windows_completed || 0);
        const total = Math.max(1, Number(progress.windows_total));
        detailText = 'Окно ' + Math.min(completed + 1, total) + ' / ' + total;
        if ((progress.cache_hits !== null && progress.cache_hits !== undefined) || (progress.cache_misses !== null && progress.cache_misses !== undefined)) {
          detailText += ' · кэш: ' + Number(progress.cache_hits || 0) + ' попаданий / ' + Number(progress.cache_misses || 0) + ' промахов';
        }
      } else if (Number(progress.targets_total) > 0) {
        detailText = 'Цели: ' + Number(progress.completed_targets || 0) + ' / ' + Number(progress.targets_total);
      } else if (currentPart) {
        detailText = 'Часть ' + (progress.current_part_position || '?') + ' / ' + (progress.parts_total || '?') + ' · ' + currentPart;
      } else if (progress.model_cache_dir) {
        detailText = 'Кэш модели: ' + progress.model_cache_dir;
      }
      if (detail) detail.textContent = detailText;
      if (data.status !== 'running') { window.location.reload(); return; }
    } catch (_error) {}
    setTimeout(poll, 1500);
  }
  setTimeout(poll, 1000);
})();
</script>
"""
    return _page("Подготовка", body, notice=notice)


def _segment_summary(
    item: dict[str, Any],
    source_names: dict[str, str] | None = None,
) -> str:
    segments = item.get("effective_segments") or item.get("segments") or []
    if not segments:
        if item["proposal_status"] == "not_found":
            reason = f"not_found: {item.get('proposal_reason') or 'unspecified'}"
            return (
                f"{reason} · требует ручной привязки"
                if item.get("needs_manual_link")
                else reason
            )
        if item.get("needs_manual_link"):
            return "требует ручной привязки"
        return "нет интервалов"
    names = item.get("audio_files") or []
    parts = []
    for index, segment in enumerate(segments):
        source_id = str(segment.get("source_audio_id") or "")
        name = (
            Path(names[index]).name
            if index < len(names) and names[index]
            else (source_names or {}).get(source_id)
            or source_id
        )
        name = _middle_ellipsis_filename(name)
        parts.append(
            f"{name}: {_format_seconds(segment['start_sec'])}–{_format_seconds(segment['end_sec'])}"
        )
    return "<br>".join(_esc(part) for part in parts)


_QUEUE_SCOPES = (
    "active",
    "needs_manual",
    "manual",
    "skipped",
    "retained",
    "changed",
    "reviewed",
    "all",
)
_QUEUE_FILTER_KEYS = (
    "volume_id",
    "story_id",
    "recording_id",
    "source_audio_id",
    "duration_min",
    "duration_max",
    "actor_id",
    "role_id",
    "review_state",
    "label_completeness",
    "quality_flag",
    "segments_source",
    "start_trimmed",
    "end_trimmed",
    "cross_file",
)


@dataclass(frozen=True)
class _QueueViewState:
    scope: str = "active"
    target_kind: str | None = None
    filters: QueueFilters = field(default_factory=QueueFilters)
    limit: int = 50
    duration_min_raw: str = ""
    duration_max_raw: str = ""
    advanced_open: bool = False

    def query_params(
        self,
        *,
        include_scope: bool = False,
        include_limit: bool = False,
        include_offset: int | None = None,
        include_advanced: bool = False,
    ) -> dict[str, str]:
        params: dict[str, str] = {}
        if include_scope:
            params["scope"] = self.scope
        if self.target_kind:
            params["target_kind"] = self.target_kind
        if include_advanced and self.advanced_open:
            params["advanced"] = "1"
        params.update(self.filters.as_query_params())
        if include_limit:
            params["limit"] = str(self.limit)
        if include_offset is not None:
            params["offset"] = str(include_offset)
        return params


def _parse_tristate_filter(value: Any) -> tuple[bool | None, bool]:
    if value is None:
        return None, True
    raw = str(value).strip().lower()
    if not raw:
        return None, True
    if raw in ("1", "true", "yes", "on"):
        return True, True
    if raw in ("0", "false", "no", "off"):
        return False, True
    return None, False


def _parse_queue_state(
    query: dict[str, Any],
    *,
    strict: bool = False,
) -> tuple[_QueueViewState, str | None]:
    errors: list[str] = []
    scope = str(query.get("scope") or "active").strip()
    if scope not in _QUEUE_SCOPES:
        message = f"Неизвестная область очереди: {scope}"
        if strict:
            errors.append(message)
        scope = "active"
    raw_target_kind = str(query.get("target_kind") or "").strip()
    target_kind = _target_kind_filter(raw_target_kind or None)
    try:
        limit = int(str(query.get("limit") or "50"))
    except ValueError:
        limit = 50
    limit = min(200, max(1, limit))

    duration_min_raw = str(query.get("duration_min") or "").strip()
    duration_max_raw = str(query.get("duration_max") or "").strip()

    def parse_duration(raw: str, label: str) -> float | None:
        if not raw:
            return None
        try:
            number = float(raw)
        except ValueError:
            errors.append(
                f"{label}: введите конечное неотрицательное число секунд."
            )
            return None
        if not math.isfinite(number) or number < 0.0:
            errors.append(
                f"{label}: значение должно быть конечным неотрицательным числом."
            )
            return None
        return number

    duration_min = parse_duration(duration_min_raw, "Минимальная длительность")
    duration_max = parse_duration(duration_max_raw, "Максимальная длительность")
    duration_error = bool(errors)
    if (
        duration_min is not None
        and duration_max is not None
        and duration_min > duration_max
    ):
        errors.append(
            "Минимальная длительность не может быть больше максимальной."
        )
        duration_error = True
    if duration_error:
        duration_min = None
        duration_max = None

    completeness = str(query.get("label_completeness") or "").strip()
    if completeness and completeness not in LABEL_COMPLETENESS_FILTERS:
        errors.append("Выберите корректный вариант полноты меток.")
        completeness = ""

    review_state = str(query.get("review_state") or "").strip()
    if review_state and review_state not in REVIEW_STATE_FILTERS:
        errors.append("Статус проверки должен быть «проверенные» или «непроверенные».")
        review_state = ""

    segments_source = str(query.get("segments_source") or "").strip()
    if segments_source and segments_source not in REVIEW_SEGMENT_SOURCES:
        errors.append("Источник интервалов должен быть «выравнивание» или «вручную».")
        segments_source = ""

    start_trimmed, start_ok = _parse_tristate_filter(query.get("start_trimmed"))
    if not start_ok:
        errors.append("Фильтр обрезки начала должен быть «любое», «обрезано» или «не обрезано».")
    end_trimmed, end_ok = _parse_tristate_filter(query.get("end_trimmed"))
    if not end_ok:
        errors.append("Фильтр обрезки конца должен быть «любое», «обрезано» или «не обрезано».")
    cross_file, cross_ok = _parse_tristate_filter(query.get("cross_file"))
    if not cross_ok:
        errors.append("Фильтр нескольких файлов должен быть «да» или «нет».")

    filters = QueueFilters()
    try:
        filters = normalize_queue_filters(
            volume_id=query.get("volume_id"),
            story_id=query.get("story_id"),
            recording_id=query.get("recording_id"),
            source_audio_id=query.get("source_audio_id"),
            duration_min=duration_min,
            duration_max=duration_max,
            actor_id=query.get("actor_id"),
            role_id=query.get("role_id"),
            review_state=review_state or None,
            label_completeness=completeness or None,
            quality_flag=query.get("quality_flag"),
            segments_source=segments_source or None,
            start_trimmed=start_trimmed,
            end_trimmed=end_trimmed,
            cross_file=cross_file,
        )
    except AnnotationError as exc:
        errors.append(str(exc))

    if strict and raw_target_kind and target_kind is None:
        errors.append("target_kind must be paragraph or direct_speech")

    error_text = "; ".join(dict.fromkeys(error for error in errors if error)) or None
    if strict and error_text:
        raise AnnotationError(error_text)
    explicit_open = str(query.get("advanced") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    return (
        _QueueViewState(
            scope=scope,
            target_kind=target_kind,
            filters=filters,
            limit=limit,
            duration_min_raw=duration_min_raw,
            duration_max_raw=duration_max_raw,
            advanced_open=bool(explicit_open or error_text),
        ),
        error_text,
    )


def _queue_state_from_form(form: dict[str, str]) -> _QueueViewState:
    query_like: dict[str, Any] = {
        "scope": form.get("queue_scope") or "active",
        "limit": form.get("queue_limit") or "50",
        "target_kind": form.get("view_target_kind") or "",
    }
    for key in _QUEUE_FILTER_KEYS:
        query_like[key] = form.get(f"filter_{key}", "")
    state, _error = _parse_queue_state(query_like)
    return state


def _queue_state_hidden_inputs(
    state: _QueueViewState,
    *,
    include_scope: bool = True,
    include_limit: bool = True,
) -> str:
    parts: list[str] = []
    if include_scope:
        parts.append(
            f'<input type="hidden" name="queue_scope" value="{_esc(state.scope)}">'
        )
    if include_limit:
        parts.append(
            f'<input type="hidden" name="queue_limit" value="{state.limit}">'
        )
    if state.target_kind:
        parts.append(
            f'<input type="hidden" name="view_target_kind" value="{_esc(state.target_kind)}">'
        )
    for key, value in state.filters.as_query_params().items():
        parts.append(
            f'<input type="hidden" name="filter_{_esc(key)}" value="{_esc(value)}">'
        )
    return "".join(parts)


def _render_queue_select(
    name: str,
    selected_value: str,
    options: list[tuple[str, str]],
    *,
    placeholder: str = "Все",
    input_id: str | None = None,
) -> str:
    rendered = [
        f'<option value=""{(" selected" if not selected_value else "")}>'
        f"{_esc(placeholder)}</option>"
    ]
    found = False
    for value, label in options:
        selected = value == selected_value
        if selected:
            found = True
        rendered.append(
            f'<option value="{_esc(value)}"{(" selected" if selected else "")}>'
            f"{_esc(label)}</option>"
        )
    if selected_value and not found:
        rendered.append(
            f'<option value="{_esc(selected_value)}" selected>'
            f"Текущее значение: {_esc(selected_value)}</option>"
        )
    select_id = input_id or f"queue-{name}"
    return (
        f'<select id="{_esc(select_id)}" name="{_esc(name)}">'
        + "".join(rendered)
        + "</select>"
    )


def _render_queue_search_combobox(
    field_id: str,
    name: str,
    label: str,
    selected_value: str,
    items: list[dict[str, str]],
    *,
    placeholder: str,
    empty_meta: str,
) -> str:
    selected = next(
        (item for item in items if str(item.get("value") or "") == selected_value),
        None,
    )
    display_value = (
        str(selected.get("label") or "")
        if selected is not None
        else selected_value
    )
    selected_meta = (
        str(selected.get("meta") or "")
        if selected is not None
        else ("Текущее значение" if selected_value else empty_meta)
    )
    return f"""
<div class="field queue-search-field">
  <label for="queue-{_esc(field_id)}-search">{_esc(label)}</label>
  <div class="combobox" data-queue-combobox="{_esc(field_id)}">
    <input type="hidden" id="queue-{_esc(field_id)}-value" name="{_esc(name)}" value="{_esc(selected_value)}">
    <div class="combobox-control">
      <input class="combobox-input" id="queue-{_esc(field_id)}-search" type="text" role="combobox"
        aria-autocomplete="list" aria-expanded="false" aria-controls="queue-{_esc(field_id)}-listbox"
        autocomplete="off" placeholder="{_esc(placeholder)}" value="{_esc(display_value)}">
      <button type="button" class="combobox-toggle" data-queue-combobox-toggle aria-label="Открыть список: {_esc(label)}">▾</button>
    </div>
    <div class="combobox-list" id="queue-{_esc(field_id)}-listbox" role="listbox" hidden></div>
    <div class="picker-hint" id="queue-{_esc(field_id)}-meta">{_esc(selected_meta)}</div>
  </div>
</div>
"""


def _render_queue_filter_script(
    actor_items: list[dict[str, str]],
    role_items: list[dict[str, str]],
) -> str:
    configs_json = _json_for_script(
        {
            "actor": {"items": actor_items, "emptyMeta": "Актёр не выбран"},
            "role": {"items": role_items, "emptyMeta": "Роль не выбрана"},
        }
    )
    return f"""
<script>
document.addEventListener('DOMContentLoaded', () => {{
  const comboboxConfigs = {configs_json};

  function normalizedSearch(value) {{
    return String(value || '')
      .normalize('NFKC')
      .toLocaleLowerCase()
      .replace(/ё/g, 'е')
      .replace(/\\s+/g, ' ')
      .trim();
  }}

  for (const [key, config] of Object.entries(comboboxConfigs)) {{
    const root = document.querySelector(`[data-queue-combobox="${{key}}"]`);
    if (!root) continue;
    const hidden = root.querySelector('input[type="hidden"]');
    const search = root.querySelector('.combobox-input');
    const toggle = root.querySelector('[data-queue-combobox-toggle]');
    const listbox = root.querySelector('.combobox-list');
    const metaEl = root.querySelector('.picker-hint');
    if (!hidden || !search || !listbox || !metaEl) continue;

    const items = (config.items || []).map((item) => ({{
      value: String(item.value || ''),
      label: String(item.label || ''),
      meta: String(item.meta || ''),
      searchText: normalizedSearch(`${{item.label || ''}} ${{item.meta || ''}} ${{item.value || ''}}`)
    }}));
    const emptyItem = {{ value: '', label: '— не выбрано —', meta: config.emptyMeta || '', searchText: '' }};
    let committedValue = hidden.value || '';
    let committedLabel = search.value || '';
    let committedMeta = metaEl.textContent || config.emptyMeta || '';

    function closeList() {{
      listbox.hidden = true;
      search.setAttribute('aria-expanded', 'false');
    }}

    function openList() {{
      listbox.hidden = false;
      search.setAttribute('aria-expanded', 'true');
    }}

    function restoreInput() {{
      search.value = committedValue ? committedLabel : '';
      metaEl.textContent = committedValue ? committedMeta : (config.emptyMeta || '');
    }}

    function renderList(query) {{
      const normalizedQuery = normalizedSearch(query);
      const matches = items.filter((item) => !normalizedQuery || item.searchText.includes(normalizedQuery));
      listbox.replaceChildren();
      for (const item of [emptyItem, ...matches]) {{
        const wrapper = document.createElement('div');
        wrapper.className = 'combobox-option';
        if (item.value === committedValue) wrapper.classList.add('active');
        wrapper.setAttribute('role', 'option');
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'combobox-option-main';
        const title = document.createElement('span');
        title.textContent = item.value ? item.label : emptyItem.label;
        button.appendChild(title);
        if (item.meta) {{
          const meta = document.createElement('span');
          meta.className = 'combobox-meta';
          meta.textContent = item.meta;
          button.appendChild(meta);
        }}
        button.addEventListener('click', () => {{
          committedValue = item.value;
          committedLabel = item.value ? item.label : '';
          committedMeta = item.meta || config.emptyMeta || '';
          hidden.value = committedValue;
          search.value = committedLabel;
          metaEl.textContent = committedValue ? committedMeta : (config.emptyMeta || '');
          closeList();
        }});
        wrapper.appendChild(button);
        listbox.appendChild(wrapper);
      }}
      if (normalizedQuery && !matches.length) {{
        const empty = document.createElement('div');
        empty.className = 'combobox-empty';
        empty.textContent = 'Ничего не найдено';
        listbox.appendChild(empty);
      }}
    }}

    function moveActive(delta) {{
      const options = Array.from(listbox.querySelectorAll('.combobox-option'));
      if (!options.length) return;
      let index = options.findIndex((option) => option.classList.contains('active'));
      index = index < 0 ? (delta > 0 ? 0 : options.length - 1) : index + delta;
      index = Math.max(0, Math.min(options.length - 1, index));
      options.forEach((option) => option.classList.remove('active'));
      options[index].classList.add('active');
      options[index].scrollIntoView({{ block: 'nearest' }});
    }}

    search.addEventListener('focus', () => {{
      renderList('');
      openList();
      search.select();
    }});
    search.addEventListener('input', () => {{
      renderList(search.value);
      openList();
    }});
    search.addEventListener('blur', () => {{
      setTimeout(() => {{
        if (!root.contains(document.activeElement)) {{
          closeList();
          restoreInput();
        }}
      }}, 120);
    }});
    search.addEventListener('keydown', (event) => {{
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {{
        event.preventDefault();
        if (listbox.hidden) {{
          renderList('');
          openList();
        }}
        moveActive(event.key === 'ArrowDown' ? 1 : -1);
      }} else if (event.key === 'Enter') {{
        event.preventDefault();
        if (!listbox.hidden) {{
          const active = listbox.querySelector('.combobox-option.active') || listbox.querySelector('.combobox-option');
          if (active) active.querySelector('button')?.click();
        }}
      }} else if (event.key === 'Escape') {{
        event.preventDefault();
        closeList();
        restoreInput();
      }}
    }});
    listbox.addEventListener('mousedown', (event) => event.preventDefault());
    if (toggle) {{
      toggle.addEventListener('mousedown', (event) => event.preventDefault());
      toggle.addEventListener('click', () => {{
        search.focus();
        renderList('');
        openList();
      }});
    }}
  }}

  const filterForm = document.getElementById('queue-filter-form');
  const advanced = document.getElementById('advanced-filters');
  const advancedInput = document.getElementById('queue-advanced-open');
  if (filterForm && advanced && advancedInput) {{
    filterForm.addEventListener('submit', () => {{
      advancedInput.value = advanced.open ? '1' : '';
    }});
  }}
}});
</script>
"""


def _render_advanced_queue_filters(
    state: _QueueViewState,
    options: dict[str, Any],
) -> tuple[str, list[dict[str, str]], list[dict[str, str]]]:
    filters = state.filters
    actor_items = [
        {
            "value": str(actor["actor_id"]),
            "label": str(actor["display_name"]),
            "meta": (
                ("Основной состав · " if actor.get("source_priority") else "")
                + f"Кредитов: {actor.get('credit_count') or 0}"
            ),
        }
        for actor in options.get("actors") or []
    ]
    role_items = [
        {
            "value": str(role["role_id"]),
            "label": str(role["display_name"]),
            "meta": (
                "Сохранённая роль · из каста"
                if role.get("origin") == "cast"
                else "Сохранённая роль"
            ),
        }
        for role in options.get("roles") or []
    ]
    actor_html = _render_queue_search_combobox(
        "actor",
        "actor_id",
        "Актёр",
        filters.actor_id or "",
        actor_items,
        placeholder="Поиск актёра...",
        empty_meta="Актёр не выбран",
    )
    role_html = _render_queue_search_combobox(
        "role",
        "role_id",
        "Роль",
        filters.role_id or "",
        role_items,
        placeholder="Поиск роли...",
        empty_meta="Роль не выбрана",
    )

    volume_options = [
        (
            str(volume["volume_id"]),
            f"Том {volume['display_number']} · {volume['title']} · {volume['volume_id']}",
        )
        for volume in options.get("volumes") or []
    ]
    kind_labels = {
        "prologue": "пролог",
        "story": "рассказ",
        "interlude": "интерлюдия",
    }
    story_options = []
    for section in options.get("sections") or []:
        kind = str(section.get("section_kind") or "")
        kind_label = kind_labels.get(kind, kind)
        title = str(section.get("title") or "").strip() or str(section["section_id"])
        label = (
            f"Том {section['volume_number']} · {title} · "
            f"раздел {section['section_ordinal']} · {section['section_id']}"
        )
        if kind_label:
            label += f" ({kind_label})"
        story_options.append(
            (f"{section['volume_id']}:{section['section_id']}", label)
        )
    recording_options = [
        (
            str(recording["recording_id"]),
            f"Том {recording['volume_number']} · {recording['title']} · {recording['recording_id']}",
        )
        for recording in options.get("recordings") or []
    ]
    filename_counts: dict[str, int] = {}
    for source in options.get("audio_sources") or []:
        file_name = str(source.get("file_name") or source.get("reference_path") or source["source_audio_id"])
        filename_counts[file_name] = filename_counts.get(file_name, 0) + 1
    audio_options = []
    for source in options.get("audio_sources") or []:
        file_name = str(source.get("file_name") or source.get("reference_path") or source["source_audio_id"])
        label = file_name
        recording_ids = list(source.get("recording_ids") or [])
        if recording_ids:
            label += f" · {', '.join(recording_ids)}"
        if filename_counts.get(file_name, 0) > 1:
            label += f" · {source['source_audio_id']}"
        audio_options.append((str(source["source_audio_id"]), label))

    quality_options = [
        (
            str(item["value"]),
            str(item["label"])
            if str(item["label"]) == str(item["value"])
            else f"{item['label']} · {item['value']}",
        )
        for item in options.get("quality_flags") or []
    ]
    completeness_options = [
        ("both_present", "Обе метки заполнены"),
        ("missing_actor", "Нет актёра (включая оба пустых)"),
        ("missing_role", "Нет роли (включая оба пустых)"),
        ("both_missing", "Обе метки отсутствуют"),
    ]
    review_state_options = [
        ("reviewed", "Проверенные"),
        ("unreviewed", "Непроверенные"),
    ]
    segments_source_options = [
        ("alignment", "Из выравнивания"),
        ("manual", "Вручную"),
    ]
    trim_options = [("1", "Обрезано"), ("0", "Не обрезано")]
    cross_options = [("1", "Да, более одного файла"), ("0", "Нет, один файл")]

    def tristate_value(value: bool | None) -> str:
        if value is None:
            return ""
        return "1" if value else "0"

    open_attr = " open" if state.advanced_open else ""
    count = filters.active_count
    html = f"""
<details class="advanced-filters" id="advanced-filters"{open_attr}>
  <summary class="button secondary" id="advanced-filters-button">
    Дополнительные фильтры
    <span class="badge info" id="active-advanced-filter-count">Активно: {count}</span>
  </summary>
  <div class="advanced-filter-grid">
    <fieldset class="filter-group">
      <legend>Длительность аудио</legend>
      <div class="filter-row">
        <div class="field">
          <label for="duration_min">Минимум, с</label>
          <input id="duration_min" name="duration_min" type="number" step="any" min="0" value="{_esc(state.duration_min_raw)}">
        </div>
        <div class="field">
          <label for="duration_max">Максимум, с</label>
          <input id="duration_max" name="duration_max" type="number" step="any" min="0" value="{_esc(state.duration_max_raw)}">
        </div>
      </div>
      <p class="picker-hint">Сумма действующих сегментов без промежутков; границы включительно.</p>
    </fieldset>
    <fieldset class="filter-group">
      <legend>Актёр и роль</legend>
      {actor_html}
      {role_html}
      <p class="picker-hint">Совпадение по сохранённым ID; непроверенные клипы не учитываются.</p>
    </fieldset>
    <fieldset class="filter-group">
      <legend>Источник</legend>
      <div class="field">
        <label for="queue-volume_id">Том</label>
        {_render_queue_select('volume_id', filters.volume_id or '', volume_options, placeholder='Все тома')}
      </div>
      <div class="field">
        <label for="queue-story_id">Рассказ / раздел</label>
        {_render_queue_select('story_id', filters.story_id or '', story_options, placeholder='Все рассказы и разделы')}
      </div>
      <div class="field">
        <label for="queue-recording_id">Запись</label>
        {_render_queue_select('recording_id', filters.recording_id or '', recording_options, placeholder='Все записи')}
      </div>
      <div class="field">
        <label for="queue-source_audio_id">Исходный аудиофайл</label>
        {_render_queue_select('source_audio_id', filters.source_audio_id or '', audio_options, placeholder='Все файлы')}
      </div>
      <p class="picker-hint">Нет отдельного номера рассказа/записи: показаны том, название, section_id, номер раздела в книге (с прологом/интерлюдиями) и recording_id; одинаковые section_id различаются по volume_id.</p>
    </fieldset>
    <fieldset class="filter-group">
      <legend>Проверка и метки</legend>
      <div class="field">
        <label for="queue-review-state">Статус проверки</label>
        {_render_queue_select('review_state', filters.review_state or '', review_state_options, placeholder='Любой статус', input_id='queue-review-state')}
      </div>
      <div class="field">
        <label for="queue-label-completeness">Полнота меток</label>
        {_render_queue_select('label_completeness', filters.label_completeness or '', completeness_options, placeholder='Любая полнота', input_id='queue-label-completeness')}
      </div>
      <div class="field">
        <label for="queue-segments-source">Источник интервалов</label>
        {_render_queue_select('segments_source', filters.segments_source or '', segments_source_options, placeholder='Любой источник', input_id='queue-segments-source')}
      </div>
      <p class="picker-hint">«Нет актёра/роли» и «обе отсутствуют» включают непроверенные клипы.</p>
    </fieldset>
    <fieldset class="filter-group">
      <legend>Качество и границы</legend>
      <div class="field">
        <label for="queue-quality-flag">Флаг качества</label>
        {_render_queue_select('quality_flag', filters.quality_flag or '', quality_options, placeholder='Любой флаг', input_id='queue-quality-flag')}
      </div>
      <div class="filter-row">
        <div class="field">
          <label for="queue-start-trimmed">Начало обрезано</label>
          {_render_queue_select('start_trimmed', tristate_value(filters.start_trimmed), trim_options, placeholder='Любое', input_id='queue-start-trimmed')}
        </div>
        <div class="field">
          <label for="queue-end-trimmed">Конец обрезан</label>
          {_render_queue_select('end_trimmed', tristate_value(filters.end_trimmed), trim_options, placeholder='Любое', input_id='queue-end-trimmed')}
        </div>
      </div>
      <div class="field">
        <label for="queue-cross-file">Несколько исходных файлов</label>
        {_render_queue_select('cross_file', tristate_value(filters.cross_file), cross_options, placeholder='Любое', input_id='queue-cross-file')}
      </div>
      <p class="picker-hint">Качество и обрезка: проверка, для непроверенных — флаги предложения.</p>
    </fieldset>
  </div>
</details>
"""
    return html, actor_items, role_items


def _render_queue(
    library: AnnotationLibrary,
    query: dict[str, str],
) -> bytes:
    state, filter_error = _parse_queue_state(query)
    try:
        offset = max(0, int(query.get("offset", "0")))
    except ValueError:
        offset = 0
    limit = state.limit
    try:
        queue_data = library.list_queue(
            scope=state.scope,
            target_kind=state.target_kind,
            filters=state.filters,
            limit=limit,
            offset=offset,
        )
        filter_options = library.queue_filter_options()
    except AnnotationError as exc:
        return _page("Очередь", "", error=str(exc))

    base_params = state.query_params(
        include_scope=True,
        include_limit=True,
    )

    def scope_link(label: str, key: str) -> str:
        params = dict(base_params)
        params["scope"] = key
        params.pop("offset", None)
        active = " active" if key == state.scope else ""
        return f'<a class="button secondary{active}" href="/queue?{urlencode(params)}">{_esc(label)}</a>'

    rows_html = []
    source_names = {
        str(source["source_audio_id"]): str(source.get("file_name") or source.get("reference_path") or source["source_audio_id"])
        for source in filter_options.get("audio_sources") or []
    }
    target_link_params = state.query_params(
        include_scope=True,
        include_limit=True,
    )
    for item in queue_data["items"]:
        badges = []
        if item["reviewed"]:
            badges.append(_badge(f"reviewed r{item['review_revision']}", "ok"))
        else:
            badges.append(_badge("unreviewed", "neutral"))
        if item["proposal_changed"]:
            badges.append(_badge("proposal changed", "warn"))
        if item.get("manual_linked"):
            badges.append(_badge("manual link", "info"))
        elif item.get("needs_manual_link"):
            badges.append(_badge("needs manual link", "bad"))
        if item.get("skipped"):
            badges.append(_badge("skipped", "warn"))
        if not item["queue_eligible"] and not item.get("skipped"):
            badges.append(_badge(item["latest_state"], "bad"))
        if item["start_trimmed"]:
            badges.append(_badge("start trimmed", "info"))
        if item["end_trimmed"]:
            badges.append(_badge("end trimmed", "info"))
        if item["cross_file"]:
            badges.append(_badge("cross-file", "info"))
        position = item.get("queue_position") or "—"
        target_href = f"/targets/{quote(item['clip_id'])}"
        if target_link_params:
            target_href += "?" + urlencode(target_link_params)
        rows_html.append(
            "<tr>"
            f"<td>{_esc(position)}</td>"
            f"<td><a class=\"mono\" href=\"{target_href}\">{_esc(item['target_id'])}</a>"
            f"<div>{''.join(badges)}</div></td>"
            f"<td>{_esc(item['snippet'])}</td>"
            f"<td><span class=\"mono\">{_esc(item['volume_id'])}</span>"
            f"<div>{_esc(item['section_title'] or item['section_id'])}</div>"
            f"<div class=\"muted\">{_esc(item['recording_id'])}</div></td>"
            f"<td>{_segment_summary(item, source_names)}</td>"
            f"<td><a href=\"{target_href}\">Открыть</a></td>"
            "</tr>"
        )
    table_html = (
        "<div class=\"panel\"><table><thead><tr><th>#</th><th>Цель</th><th>Текст</th>"
        "<th>Том / раздел / запись</th><th>Интервалы</th><th></th></tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
        if rows_html
        else (
            '<div class="panel muted">Ничего не найдено по выбранным фильтрам. '
            "Измените условия или нажмите «Сбросить».</div>"
            if state.target_kind or state.filters.active_count
            else '<div class="panel muted">В выбранной области нет записей.</div>'
        )
    )
    total = queue_data["total"]
    pager_parts = []
    if offset > 0:
        prev_params = state.query_params(
            include_scope=True,
            include_limit=True,
            include_offset=max(0, offset - limit),
        )
        pager_parts.append(f'<a class="button secondary" href="/queue?{urlencode(prev_params)}">← Назад</a>')
    if offset + limit < total:
        next_params = state.query_params(
            include_scope=True,
            include_limit=True,
            include_offset=offset + limit,
        )
        pager_parts.append(f'<a class="button secondary" href="/queue?{urlencode(next_params)}">Вперёд →</a>')
    pager_parts.append(
        f'<span class="muted">Показано {offset + 1 if total else 0}–{min(offset + limit, total)} из {total}</span>'
    )
    kind_labels = {
        "direct_speech": "Только прямая речь",
        "paragraph": "Остальные (абзацы)",
    }
    kind_options = [
        f'<option value=""{(" selected" if not state.target_kind else "")}>Все типы</option>',
        f'<option value="direct_speech"{(" selected" if state.target_kind == "direct_speech" else "")}>Только прямая речь</option>',
        f'<option value="paragraph"{(" selected" if state.target_kind == "paragraph" else "")}>Остальные (абзацы)</option>',
    ]
    advanced_html, actor_items, role_items = _render_advanced_queue_filters(
        state,
        filter_options,
    )
    reset_params: dict[str, str] = {"scope": state.scope, "limit": str(limit)}
    if state.target_kind:
        reset_params["target_kind"] = state.target_kind
    resume_params = state.filters.as_query_params()
    if state.target_kind:
        resume_params["target_kind"] = state.target_kind
    resume_href = "/review" + (f"?{urlencode(resume_params)}" if resume_params else "")
    filter_form = f"""
<form class="panel queue-filters" id="queue-filter-form" method="get" action="/queue">
  <input type="hidden" name="scope" value="{_esc(state.scope)}">
  <input type="hidden" name="limit" value="{limit}">
  <input type="hidden" name="advanced" id="queue-advanced-open" value="{'1' if state.advanced_open else ''}">
  <div class="queue-filter-top">
    <div class="field">
      <label for="target_kind">Тип цели</label>
      <select id="target_kind" name="target_kind">{''.join(kind_options)}</select>
    </div>
  </div>
  {advanced_html}
  <div class="filter-actions">
    <button type="submit">Применить</button>
    <a class="button secondary" href="/queue?{urlencode(reset_params)}">Сбросить</a>
  </div>
</form>
{_render_queue_filter_script(actor_items, role_items)}
"""
    applied_filters = []
    if state.filters.volume_id:
        applied_filters.append(f"том {state.filters.volume_id}")
    if state.filters.story_id:
        applied_filters.append(f"раздел {state.filters.story_id}")
    if state.filters.recording_id:
        applied_filters.append(f"запись {state.filters.recording_id}")
    if state.filters.source_audio_id:
        applied_filters.append(f"файл {state.filters.source_audio_id}")
    if state.filters.segments_source:
        applied_filters.append(f"источник интервалов {state.filters.segments_source}")
    applied_suffix = (
        " · дополнительные фильтры: " + ", ".join(applied_filters)
        if applied_filters
        else ""
    )
    body = f"""
<h1>Очередь проверки</h1>
<p class="muted">Область: <span class="mono">{_esc(state.scope)}</span>
{(' · тип ' + _esc(kind_labels.get(state.target_kind, state.target_kind))) if state.target_kind else ''}
{_esc(applied_suffix)}</p>
<p><a class="button" href="{resume_href}">Продолжить с первого непроверенного</a></p>
{filter_form}
<p class="queue-match-count" id="queue-match-count">Совпадений: <strong>{total}</strong></p>
<div class="grid">
  <div class="stat"><div class="value">{_esc(queue_data['active_total'])}</div><div class="label">В активной очереди</div></div>
  <div class="stat"><div class="value">{_esc(queue_data['reviewed_total'])}</div><div class="label">Проверено</div></div>
  <div class="stat"><div class="value">{_esc(queue_data['unreviewed_total'])}</div><div class="label">Осталось</div></div>
  <div class="stat"><div class="value">{_esc(queue_data['skipped_total'])}</div><div class="label">Пропущено</div></div>
  <div class="stat"><div class="value">{_esc(queue_data.get('manual_total', 0))}</div><div class="label">Ручных привязок</div></div>
  <div class="stat"><div class="value">{_esc(queue_data.get('needs_manual_total', 0))}</div><div class="label">Ждут ручной привязки</div></div>
</div>
<p class="pager">{''.join(scope_link(label, key) for label, key in [('Активная', 'active'), ('Требуют ручной привязки', 'needs_manual'), ('Ручные привязки', 'manual'), ('Пропущенные', 'skipped'), ('Сохранённые / not found', 'retained'), ('Изменённые предложения', 'changed'), ('Проверенные', 'reviewed'), ('Все', 'all')])}</p>
{table_html}
<div class="pager">{''.join(pager_parts)}</div>
"""
    return _page("Очередь", body, error=filter_error)


def _render_segment_table(segments: list[dict[str, Any]], *, raw_segments: list[dict[str, Any]] | None = None) -> str:
    if not segments:
        return '<p class="muted">Интервалов нет.</p>'
    raw_segments = raw_segments or []
    show_availability = any(
        str(segment.get("availability") or "—") != "available"
        for segment in segments
        if isinstance(segment, dict)
    )
    rows = []
    for index, segment in enumerate(segments):
        raw = raw_segments[index] if index < len(raw_segments) and isinstance(raw_segments[index], dict) else {}
        audio_file = raw.get("audio_file") or segment.get("local_path") or segment.get("audio_file") or ""
        full_file_name = segment.get("file_name") or Path(str(audio_file)).name or str(audio_file)
        file_name = _middle_ellipsis_filename(full_file_name)
        source_id = segment.get("source_audio_id") or "—"
        duration = segment.get("duration_seconds")
        availability_cell = (
            f"<td>{_esc(segment.get('availability') or '—')}</td>"
            if show_availability
            else ""
        )
        rows.append(
            "<tr>"
            f"<td>{index + 1}</td>"
            f"<td><span class=\"mono filename\" title=\"{_esc(full_file_name)}\">{_esc(file_name)}</span></td>"
            f"<td class=\"mono\">{_esc(source_id)}</td>"
            f"<td class=\"mono\">{_format_seconds(segment.get('start_sec'))} – {_format_seconds(segment.get('end_sec'))}</td>"
            f"<td>{_format_seconds(duration)}</td>"
            f"{availability_cell}"
            "</tr>"
        )
    availability_header = "<th>Доступность</th>" if show_availability else ""
    return (
        "<table class=\"segments\"><thead><tr><th>#</th><th>Файл</th><th>Source ID</th>"
        f"<th>Интервал</th><th>Длительность файла</th>{availability_header}</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _format_edit_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return f"{number:.3f}" if math.isfinite(number) else str(value)
    return str(value)


def _segment_info_lookup(detail: dict[str, Any]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    candidates: list[Any] = []
    review = detail.get("review")
    if isinstance(review, dict):
        candidates.append(review.get("segment_details"))
    proposal = detail.get("current_proposal")
    if isinstance(proposal, dict):
        candidates.append(proposal.get("segment_details"))
    basis = detail.get("basis_proposal")
    if isinstance(basis, dict):
        candidates.append(basis.get("segment_details"))
    for candidate in candidates:
        if not isinstance(candidate, list):
            continue
        for segment in candidate:
            if not isinstance(segment, dict):
                continue
            source_id = segment.get("source_audio_id")
            if isinstance(source_id, str) and source_id not in lookup:
                lookup[source_id] = segment
    return lookup


def _effective_label_values(
    detail: dict[str, Any],
    edited_labels: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stored_review = detail.get("review")
    review = stored_review or {}
    defaults = detail.get("label_defaults") or {}
    role_id = str(
        review.get("role_id")
        or (defaults.get("role_id") if stored_review is None else "")
        or ""
    )
    values: dict[str, Any] = {
        "role_choice": f"role:{role_id}" if role_id else "",
        "actor_id": str(
            review.get("actor_id")
            or (defaults.get("actor_id") if stored_review is None else "")
            or ""
        ),
        "role_evidence": str(review.get("role_evidence") or ""),
        "cast_credit_id": str(
            review.get("cast_credit_id")
            or (defaults.get("cast_credit_id") if stored_review is None else "")
            or ""
        ),
        "scene_id": str(review.get("scene_id") or ""),
        "quality_flags": list(review.get("quality_flags") or []),
        "custom_quality_flags": "",
        "notes": str(review.get("notes") or ""),
    }
    if edited_labels:
        values.update(edited_labels)
    role_choice = str(values.get("role_choice") or "")
    if role_choice and ":" not in role_choice:
        role_choice = f"role:{role_choice}"
    values["role_choice"] = role_choice
    quality_flags = values.get("quality_flags") or []
    if isinstance(quality_flags, str):
        quality_flags = [
            item.strip()
            for item in re.split(r"[,\n]+", quality_flags)
            if item.strip()
        ]
    values["quality_flags"] = [str(item).strip() for item in quality_flags if str(item).strip()]
    return values


def _role_option_label(item: dict[str, Any]) -> str:
    name = str(item.get("name") or item.get("display_name") or "")
    if item.get("role_id"):
        suffix = " · из каста" if item.get("origin") == "cast" else ""
        return f"{name}{suffix}"
    count = item.get("candidate_count")
    count_text = f" ({count})" if isinstance(count, int) and count else ""
    return f"{name} · из каста{count_text}"


def _selected_role_option(
    role_options: list[dict[str, Any]],
    selected_value: str,
) -> dict[str, Any] | None:
    return next(
        (
            item
            for item in role_options
            if str(item.get("value") or "") == selected_value
        ),
        None,
    )


def _render_role_combobox(
    role_options: list[dict[str, Any]],
    selected_value: str,
) -> str:
    selected = _selected_role_option(role_options, selected_value)
    display_value = str(selected.get("name") or "") if selected else selected_value
    selected_meta = (
        _role_option_label(selected)
        if selected is not None
        else ("Текущее значение" if selected_value else "Роль не выбрана")
    )
    return (
        '<div class="combobox" id="role-combobox">'
        f'<input type="hidden" id="role-value" name="role_id" form="boundary-form" value="{_esc(selected_value)}">'
        '<div class="combobox-control">'
        f'<input class="combobox-input" id="role-search" type="text" role="combobox"'
        ' aria-autocomplete="list" aria-expanded="false" aria-controls="role-listbox"'
        f' autocomplete="off" placeholder="Поиск роли..." value="{_esc(display_value)}">'
        '<button type="button" class="combobox-toggle" id="role-toggle" aria-label="Открыть список ролей">▾</button>'
        '</div>'
        '<div class="combobox-list" id="role-listbox" role="listbox" hidden></div>'
        f'<div class="picker-hint" id="role-selected-meta">{_esc(selected_meta)}</div>'
        '</div>'
    )


def _render_actor_combobox(
    actors: list[dict[str, Any]],
    selected_actor_id: str,
) -> str:
    selected_actor = next(
        (
            actor
            for actor in actors
            if str(actor.get("actor_id") or "") == selected_actor_id
        ),
        None,
    )
    display_value = (
        str(selected_actor.get("display_name") or "")
        if selected_actor is not None
        else selected_actor_id
    )
    selected_meta = (
        "Актёр подтверждён"
        if selected_actor is not None
        else ("Текущее значение" if selected_actor_id else "Актёр не подтверждён")
    )
    return (
        '<div class="combobox" id="actor-combobox">'
        f'<input type="hidden" id="actor-value" name="actor_id" form="boundary-form" value="{_esc(selected_actor_id)}">'
        '<div class="combobox-control">'
        f'<input class="combobox-input" id="actor-search" type="text" role="combobox"'
        ' aria-autocomplete="list" aria-expanded="false" aria-controls="actor-listbox"'
        f' autocomplete="off" placeholder="Поиск актёра..." value="{_esc(display_value)}">'
        '<button type="button" class="combobox-toggle" id="actor-toggle" aria-label="Открыть список актёров">▾</button>'
        '</div>'
        '<div class="combobox-list" id="actor-listbox" role="listbox" hidden></div>'
        f'<div class="picker-hint" id="actor-selected-meta">{_esc(selected_meta)}</div>'
        '</div>'
    )


def _render_cast_candidates(
    candidates: list[dict[str, Any]],
    selected_credit_id: str,
    *,
    has_role: bool = True,
) -> str:
    empty_checked = " checked" if not selected_credit_id else ""
    options = [
        '<label class="candidate-option">'
        f'<input type="radio" name="cast_credit_id" value="" form="boundary-form"{empty_checked}>'
        '<span><strong>Без кредита каста</strong></span>'
        "</label>"
    ]
    for candidate in candidates:
        credit_id = str(candidate["cast_credit_id"])
        checked = " checked" if credit_id == selected_credit_id else ""
        raw_item = str(candidate.get("raw_item") or "")
        provenance = str(candidate.get("provenance") or "")
        options.append(
            '<label class="candidate-option">'
            f'<input type="radio" name="cast_credit_id" value="{_esc(credit_id)}"'
            ' form="boundary-form"'
            f' data-actor-id="{_esc(candidate.get("actor_id") or "")}"'
            f' data-actor-name="{_esc(candidate.get("actor_name") or "")}"'
            f' data-provenance="{_esc(provenance)}"{checked}>'
            "<span>"
            f"<strong>{_esc(candidate.get('actor_name') or candidate.get('credited_person') or '')}</strong>"
            f" — {_esc(candidate.get('clean_label') or '')}"
            f'<span class="candidate-meta">{_esc(provenance)} · исходно: {_esc(raw_item)}</span>'
            "</span></label>"
        )
    note = ""
    if not candidates:
        note = (
            '<p class="picker-hint">Совпадений в касте нет. Актёра можно подтвердить вручную или оставить неизвестным.</p>'
            if has_role
            else '<p class="picker-hint">Выберите роль, чтобы увидеть кандидатов из каста.</p>'
        )
    return (
        '<fieldset class="candidate-box" id="cast-candidates">'
        '<legend>Кандидаты из каста</legend>'
        + "".join(options)
        + note
        + "</fieldset>"
    )


def _render_label_sidebar(
    detail: dict[str, Any],
    values: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    details_open: bool = False,
) -> str:
    options = detail.get("label_options") or {}
    role_options = list(options.get("roles") or [])
    actors = list(options.get("actors") or [])
    scene_suggestions = list(options.get("scene_suggestions") or [])
    quality_catalog = list(options.get("quality_flags") or [])
    selected_flags = list(values.get("quality_flags") or [])
    known_flag_values = {str(item["value"]) for item in quality_catalog}

    flag_inputs = [
        '<input type="hidden" name="quality_flags_present" value="1" form="boundary-form">',
        '<input type="hidden" name="quality_flags" value="" form="boundary-form">',
    ]
    for item in quality_catalog:
        flag_value = str(item["value"])
        checked = " checked" if flag_value in selected_flags else ""
        flag_inputs.append(
            '<label>'
            f'<input type="checkbox" name="quality_flags" value="{_esc(flag_value)}" form="boundary-form"{checked}>'
            f"{_esc(item['label'])}"
            f' <span class="mono muted">{_esc(flag_value)}</span>'
            "</label>"
        )
    for flag_value in selected_flags:
        if flag_value in known_flag_values:
            continue
        flag_inputs.append(
            '<label>'
            f'<input type="checkbox" name="quality_flags" value="{_esc(flag_value)}" form="boundary-form" checked>'
            f'{_esc(flag_value)}'
            "</label>"
        )

    scene_values = [str(item["scene_id"]) for item in scene_suggestions]
    current_scene = str(values.get("scene_id") or "")
    if current_scene and current_scene not in scene_values:
        scene_values.insert(0, current_scene)
    datalist_options = "".join(
        f'<option value="{_esc(scene_id)}"></option>' for scene_id in scene_values
    )
    details_open_attr = " open" if details_open else ""
    inherited_hint = ""
    if detail.get("label_defaults") and detail.get("review") is None:
        inherited_hint = (
            '<p class="picker-hint">Актёр и роль перенесены из предыдущего абзаца '
            "и сохранятся вместе с проверкой.</p>"
        )

    return f"""
<aside class="review-sidebar" id="labels-editor" aria-label="Роль, актёр и метки">
  <div class="panel sidebar-panel">
    <h2>Роль и актёр</h2>
    <div class="sidebar-field">
      <label for="role-search">Роль</label>
      {_render_role_combobox(role_options, str(values.get("role_choice") or ""))}
    </div>
    <div class="sidebar-field">
      <label for="actor-search">Актёр</label>
      {_render_actor_combobox(actors, str(values.get("actor_id") or ""))}
    </div>
    {_render_cast_candidates(
        candidates,
        str(values.get("cast_credit_id") or ""),
        has_role=bool(str(values.get("role_choice") or "").strip()),
    )}
    <p class="candidate-status" id="candidate-status"></p>
    {inherited_hint}
    <div class="sidebar-field">
      <label for="role-evidence">Основание роли</label>
      <input form="boundary-form" id="role-evidence" name="role_evidence" type="text" value="{_esc(values.get('role_evidence') or '')}" placeholder="Ремарка или контекст">
    </div>
    <p class="picker-hint">Неизвестная роль, актёр или оба значения допустимы. Кредит каста подтверждает актёра; если у роли в касте один актёр, он выбирается автоматически.</p>
  </div>
  <div class="panel sidebar-panel">
    <details class="sidebar-details" id="label-details"{details_open_attr}>
      <summary>Сцена, флаги и заметки</summary>
      <div class="sidebar-field">
        <label for="scene-id">Сцена</label>
        <input form="boundary-form" id="scene-id" name="scene_id" type="text" list="scene-suggestions" value="{_esc(values.get('scene_id') or '')}" placeholder="scene-01">
        <datalist id="scene-suggestions">{datalist_options}</datalist>
        <span class="picker-hint">Можно повторять на соседних клипах и частях MP3.</span>
      </div>
      <div class="sidebar-field">
        <label for="custom-quality-flags">Другие флаги (через запятую)</label>
        <input form="boundary-form" id="custom-quality-flags" name="custom_quality_flags" type="text" value="{_esc(values.get('custom_quality_flags') or '')}" placeholder="custom_flag">
      </div>
      <div class="sidebar-field">
        <label>Флаги качества</label>
        <div class="quality-grid">{''.join(flag_inputs)}</div>
      </div>
      <div class="sidebar-field">
        <label for="review-notes">Заметки</label>
        <textarea form="boundary-form" id="review-notes" name="notes" rows="3" placeholder="Локальные заметки">{_esc(values.get('notes') or '')}</textarea>
      </div>
    </details>
  </div>
</aside>
"""


def _render_boundary_editor(
    detail: dict[str, Any],
    segments: list[dict[str, Any]],
    *,
    manual_mode: bool = False,
    start_trimmed: bool = False,
    end_trimmed: bool = False,
    has_error: bool = False,
    view_target_kind: str | None = None,
    queue_state: _QueueViewState | None = None,
    can_skip: bool = True,
    manual_url: str | None = None,
    normal_editor_url: str | None = None,
) -> str:
    clip_id = detail["clip"]["clip_id"]
    if queue_state is None:
        queue_state = _QueueViewState(
            target_kind=_target_kind_filter(view_target_kind)
        )
    view_target_kind = queue_state.target_kind
    lookup = _segment_info_lookup(detail)
    role_options_json = _json_for_script(
        list((detail.get("label_options") or {}).get("roles") or [])
    )
    actor_options_json = _json_for_script(
        list((detail.get("label_options") or {}).get("actors") or [])
    )
    pinned_roles_json = _json_for_script(
        list((detail.get("label_options") or {}).get("pinned_roles") or [])
    )
    cast_links_json = _json_for_script(
        list((detail.get("label_options") or {}).get("cast_links") or [])
    )
    manual_locator = detail.get("manual_locator") or {}
    parts = [
        dict(part)
        for part in manual_locator.get("parts") or []
        if isinstance(part, dict) and part.get("source_audio_id")
    ]
    parts_by_id = {
        str(part["source_audio_id"]): part for part in parts
    }
    manual_parts_json = _json_for_script(parts)
    manual_mode_json = _json_for_script(bool(manual_mode))
    parts_by_id_json = _json_for_script(
        {
            source_id: {
                "file_name": part.get("file_name"),
                "duration_seconds": part.get("duration_seconds"),
                "availability": part.get("availability"),
            }
            for source_id, part in parts_by_id.items()
        }
    )
    show_availability = any(
        str(
            (
                parts_by_id.get(str(segment.get("source_audio_id") or ""))
                or lookup.get(str(segment.get("source_audio_id") or ""), {})
            ).get("availability")
            or "—"
        )
        != "available"
        for segment in (
            segments
            if segments
            else (parts if manual_mode else [])
        )
        if isinstance(segment, dict)
    )
    rows: list[str] = []
    for index, segment in enumerate(segments):
        segment = segment if isinstance(segment, dict) else {}
        source_id = str(segment.get("source_audio_id") or "")
        info = parts_by_id.get(source_id) or lookup.get(source_id, {})
        file_name = (
            info.get("file_name")
            or Path(str(info.get("audio_file") or "")).name
            or source_id
            or "—"
        )
        display_file_name = _middle_ellipsis_filename(file_name)
        duration = info.get("duration_seconds")
        duration_attr = (
            f' max="{_esc(f"{float(duration):.6f}")}"'
            if isinstance(duration, (int, float)) and math.isfinite(float(duration))
            else ""
        )
        start_value = _format_edit_value(segment.get("start_sec"))
        end_value = _format_edit_value(segment.get("end_sec"))
        availability_cell = (
            f'<td class="segment-availability">{_esc(info.get("availability") or "—")}</td>'
            if show_availability
            else ""
        )
        if manual_mode:
            option_values = []
            seen_ids: set[str] = set()
            for part in parts:
                part_id = str(part["source_audio_id"])
                seen_ids.add(part_id)
                part_name = str(part.get("file_name") or part_id)
                part_duration = part.get("duration_seconds")
                availability = str(part.get("availability") or "—")
                suffix = f" · {_format_seconds(part_duration)}"
                if availability != "available":
                    suffix += f" · {availability}"
                selected_attr = " selected" if part_id == source_id else ""
                option_values.append(
                    f'<option value="{_esc(part_id)}"{selected_attr}>'
                    f'{_esc(part_name + suffix)}</option>'
                )
            if source_id and source_id not in seen_ids:
                option_values.append(
                    f'<option value="{_esc(source_id)}" selected>{_esc(source_id)}</option>'
                )
            source_control = (
                f'<select name="segment_{index}_source_audio_id" data-field="source">'
                + "".join(option_values)
                + "</select>"
            )
            source_cell = (
                f"{source_control}"
                f'<div class="source-meta mono" title="{_esc(source_id)}">{_esc(source_id)}</div>'
            )
            action_cell = (
                '<td><button type="button" class="secondary" data-remove-segment>'
                "Удалить</button></td>"
            )
            duration_data = (
                f"{float(duration):.6f}"
                if isinstance(duration, (int, float))
                and math.isfinite(float(duration))
                else ""
            )
            row_attrs = (
                f' data-source-audio-id="{_esc(source_id)}"'
                f' data-duration="{_esc(duration_data)}"'
            )
            source_input = ""
        else:
            source_cell = (
                f'<span class="mono filename" title="{_esc(file_name)}">'
                f"{_esc(display_file_name)}</span>"
                f'<div class="source-meta mono" title="{_esc(source_id)}">'
                f"{_esc(source_id)}</div>"
            )
            action_cell = ""
            row_attrs = f' data-source-audio-id="{_esc(source_id)}"'
            source_input = (
                f'<input type="hidden" name="segment_{index}_source_audio_id" '
                f'value="{_esc(source_id)}">'
            )
        rows.append(
            f'<tr class="segment-editor-row"{row_attrs}>'
            f'<td class="segment-index">{index + 1}</td>'
            f"<td>{source_cell}</td>"
            f'<td class="mono segment-duration">{_format_seconds(duration)}</td>'
            f"<td>{source_input}"
            f'<input type="number" name="segment_{index}_start_sec" data-field="start" '
            f'step="any" min="0"{duration_attr} required value="{_esc(start_value)}"></td>'
            f'<td><input type="number" name="segment_{index}_end_sec" data-field="end" '
            f'step="any" min="0"{duration_attr} required value="{_esc(end_value)}"></td>'
            f"{availability_cell}"
            f"{action_cell}"
            "</tr>"
        )
    availability_header = "<th>Доступность</th>" if show_availability else ""
    action_header = "<th>Действие</th>" if manual_mode else ""
    if manual_mode:
        table_html = (
            '<table class="segments segment-editor"><thead><tr><th>#</th><th>Источник</th>'
            f"<th>Длительность</th><th>Начало, с</th><th>Конец, с</th>{availability_header}{action_header}"
            '</tr></thead><tbody id="segment-editor-body">'
            + "".join(rows)
            + "</tbody></table>"
            '<div class="manual-segment-actions">'
            '<button type="button" class="secondary" id="add-segment">Добавить сегмент</button>'
            '<span class="muted" id="manual-segments-status">'
            + (
                "Выберите строку и отметьте начало и конец в локаторе."
                if rows
                else "Сегменты ещё не заданы. Добавьте интервал."
            )
            + "</span></div>"
        )
    else:
        table_html = (
            '<table class="segments segment-editor"><thead><tr><th>#</th><th>Источник</th>'
            f"<th>Длительность</th><th>Начало, с</th><th>Конец, с</th>{availability_header}"
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
            if rows
            else '<p class="warning">В редакторе нет сегментов.</p>'
        )
    target_base = f"/api/targets/{quote(clip_id)}"
    clip_url = f"{target_base}/playback.wav?{urlencode({'mode': 'clip'})}"
    context_params = {
        "mode": "context",
        "context_sec": f"{DEFAULT_CONTEXT_SECONDS:g}",
    }
    context_url = f"{target_base}/playback.wav?{urlencode(context_params)}"
    restore_params: dict[str, str] = queue_state.query_params()
    restore_params["restore"] = "proposal"
    restore_url = f"/targets/{quote(clip_id)}?{urlencode(restore_params)}"
    view_kind_input = _queue_state_hidden_inputs(
        queue_state,
        include_scope=False,
        include_limit=False,
    )
    start_checked = " checked" if start_trimmed else ""
    end_checked = " checked" if end_trimmed else ""
    skip_button = (
        f'<button type="submit" name="after" value="next" '
        f'formaction="/targets/{quote(clip_id)}/skip" formmethod="post" '
        f'class="secondary" data-preserve-scroll="1">Пропустить</button>'
        if can_skip
        else ""
    )
    script = f"""
<script>
document.addEventListener('DOMContentLoaded', () => {{
  const clipId = {_json_for_script(clip_id)};
  const pageHasError = {_json_for_script(has_error)};
  const player = document.getElementById('review-player');
  const statusEl = document.getElementById('playback-status');
  const planEl = document.getElementById('playback-plan');
  const contextInput = document.getElementById('context-seconds');
  const getRows = () => Array.from(document.querySelectorAll('.segment-editor-row'));
  const manualMode = {manual_mode_json};
  const manualParts = {manual_parts_json};
  const manualPartsById = {parts_by_id_json};
  const showAvailabilityColumn = {_json_for_script(bool(show_availability))};
  const segmentBody = document.getElementById('segment-editor-body');
  const segmentCountInput = document.getElementById('segment-count');
  let activeManualRow = null;
  let locatorWindow = null;
  const SCROLL_KEY = 'annotation-review-scroll';
  const castRoleOptions = {role_options_json};
  const castActorOptions = {actor_options_json};
  const initialPinnedRoleKeys = {pinned_roles_json};
  const castLinks = {cast_links_json};
  let pinnedRoleKeys = [...initialPinnedRoleKeys];
  const roleCombobox = document.getElementById('role-combobox');
  const roleValue = document.getElementById('role-value');
  const roleSearch = document.getElementById('role-search');
  const roleToggle = document.getElementById('role-toggle');
  const roleListbox = document.getElementById('role-listbox');
  const roleSelectedMeta = document.getElementById('role-selected-meta');
  const actorCombobox = document.getElementById('actor-combobox');
  const actorValue = document.getElementById('actor-value');
  const actorSearch = document.getElementById('actor-search');
  const actorToggle = document.getElementById('actor-toggle');
  const actorListbox = document.getElementById('actor-listbox');
  const actorSelectedMeta = document.getElementById('actor-selected-meta');
  const castCandidatesEl = document.getElementById('cast-candidates');
  const candidateStatus = document.getElementById('candidate-status');
  const roleLabels = {{
    clip: 'Клип',
    context_before: 'Контекст до',
    context_after: 'Контекст после'
  }};

  function captureScrollState() {{
    try {{
      const editor = document.getElementById('boundary-editor');
      if (editor) {{
        const rect = editor.getBoundingClientRect();
        if (rect.bottom > 0 && rect.top < window.innerHeight) {{
          sessionStorage.setItem(SCROLL_KEY, JSON.stringify({{
            anchor: 'boundary-editor',
            offset: rect.top
          }}));
          return;
        }}
      }}
      sessionStorage.setItem(SCROLL_KEY, JSON.stringify({{y: window.scrollY}}));
    }} catch (_) {{}}
  }}

  function restoreScrollState() {{
    try {{
      const raw = sessionStorage.getItem(SCROLL_KEY);
      if (!raw) return;
      sessionStorage.removeItem(SCROLL_KEY);
      if (pageHasError) return;
      const position = JSON.parse(raw);
      requestAnimationFrame(() => {{
        if (position.anchor) {{
          const anchor = document.getElementById(position.anchor);
          if (anchor) {{
            const y = anchor.getBoundingClientRect().top + window.scrollY + Number(position.offset || 0);
            window.scrollTo(0, Math.max(0, y));
            return;
          }}
        }}
        window.scrollTo(0, Math.max(0, Number(position.y || 0)));
      }});
    }} catch (_) {{}}
  }}

  restoreScrollState();
  document.querySelectorAll('[data-preserve-scroll="1"]').forEach((button) => {{
    button.addEventListener('click', captureScrollState);
  }});

  function collectSegments() {{
    return getRows().map((row) => {{
      const sourceSelect = row.querySelector('[data-field="source"]');
      const startInput = row.querySelector('[data-field="start"]');
      const endInput = row.querySelector('[data-field="end"]');
      const parseValue = (input) => input.value.trim() === '' ? null : Number(input.value);
      return {{
        source_audio_id: sourceSelect ? sourceSelect.value : (row.dataset.sourceAudioId || ''),
        start_sec: parseValue(startInput),
        end_sec: parseValue(endInput)
      }};
    }});
  }}

  function manualPartDuration(sourceId) {{
    const part = manualPartsById[sourceId || ''];
    const value = part ? Number(part.duration_seconds) : NaN;
    return Number.isFinite(value) && value > 0 ? value : 0;
  }}

  function updateManualRowSource(row, sourceId) {{
    if (!row) return;
    row.dataset.sourceAudioId = sourceId || '';
    const info = manualPartsById[sourceId || ''] || {{}};
    const duration = manualPartDuration(sourceId);
    row.dataset.duration = duration > 0 ? duration.toFixed(6) : '';
    const durationCell = row.querySelector('.segment-duration');
    if (durationCell) {{
      durationCell.textContent = duration > 0 ? `${{duration.toFixed(3)}} s` : '?';
    }}
    const sourceMeta = row.querySelector('.source-meta');
    if (sourceMeta) sourceMeta.textContent = sourceId || '—';
    const availabilityCell = row.querySelector('.segment-availability');
    if (availabilityCell) availabilityCell.textContent = info.availability || '—';
    for (const input of row.querySelectorAll('[data-field="start"], [data-field="end"]')) {{
      if (duration > 0) input.max = duration.toFixed(6);
      else input.removeAttribute('max');
    }}
  }}

  function setActiveManualRow(row) {{
    activeManualRow = row || null;
    for (const candidate of getRows()) {{
      candidate.classList.toggle('active', candidate === activeManualRow);
    }}
  }}

  function createManualRow(segment = {{}}) {{
    const row = document.createElement('tr');
    row.className = 'segment-editor-row';
    const indexCell = document.createElement('td');
    indexCell.className = 'segment-index';
    indexCell.textContent = String(getRows().length + 1);
    row.appendChild(indexCell);

    const sourceCell = document.createElement('td');
    const select = document.createElement('select');
    select.dataset.field = 'source';
    for (const part of manualParts) {{
      const option = document.createElement('option');
      option.value = part.source_audio_id || '';
      let label = part.file_name || option.value;
      const duration = Number(part.duration_seconds);
      if (Number.isFinite(duration) && duration > 0) label += ` · ${{duration.toFixed(3)}} s`;
      if (part.availability && part.availability !== 'available') label += ` · ${{part.availability}}`;
      option.textContent = label;
      select.appendChild(option);
    }}
    const selectedId = segment.source_audio_id
      || (manualParts[0] ? manualParts[0].source_audio_id : '');
    if (selectedId) select.value = selectedId;
    sourceCell.appendChild(select);
    const sourceMeta = document.createElement('div');
    sourceMeta.className = 'source-meta mono';
    sourceCell.appendChild(sourceMeta);
    row.appendChild(sourceCell);

    const durationCell = document.createElement('td');
    durationCell.className = 'mono segment-duration';
    row.appendChild(durationCell);

    for (const field of ['start', 'end']) {{
      const cell = document.createElement('td');
      const input = document.createElement('input');
      input.type = 'number';
      input.step = 'any';
      input.min = '0';
      input.required = true;
      input.dataset.field = field;
      const initial = field === 'start' ? segment.start_sec : segment.end_sec;
      input.value = initial === null || initial === undefined ? '' : Number(initial).toFixed(3);
      cell.appendChild(input);
      row.appendChild(cell);
    }}

    if (showAvailabilityColumn) {{
      const availabilityCell = document.createElement('td');
      availabilityCell.className = 'segment-availability';
      row.appendChild(availabilityCell);
    }}

    const actionCell = document.createElement('td');
    const removeButton = document.createElement('button');
    removeButton.type = 'button';
    removeButton.className = 'secondary';
    removeButton.dataset.removeSegment = '1';
    removeButton.textContent = 'Удалить';
    actionCell.appendChild(removeButton);
    row.appendChild(actionCell);

    updateManualRowSource(row, select.value || selectedId || '');
    return row;
  }}

  function reindexManualRows() {{
    const allRows = getRows();
    allRows.forEach((row, index) => {{
      const sourceSelect = row.querySelector('[data-field="source"]');
      if (sourceSelect) sourceSelect.name = `segment_${{index}}_source_audio_id`;
      const startInput = row.querySelector('[data-field="start"]');
      if (startInput) startInput.name = `segment_${{index}}_start_sec`;
      const endInput = row.querySelector('[data-field="end"]');
      if (endInput) endInput.name = `segment_${{index}}_end_sec`;
      const indexCell = row.querySelector('.segment-index');
      if (indexCell) indexCell.textContent = String(index + 1);
    }});
    if (segmentCountInput) segmentCountInput.value = String(allRows.length);
  }}

  function ensureManualRow() {{
    if (activeManualRow && document.body.contains(activeManualRow)) return activeManualRow;
    const existing = getRows()[0];
    if (existing) {{
      setActiveManualRow(existing);
      return existing;
    }}
    const row = createManualRow({{}});
    if (segmentBody) segmentBody.appendChild(row);
    reindexManualRows();
    setActiveManualRow(row);
    return row;
  }}

  function renderPlan(plan) {{
    planEl.replaceChildren();
    const list = document.createElement('ol');
    list.className = 'playback-plan';
    for (const segment of plan.segments || []) {{
      const item = document.createElement('li');
      const role = roleLabels[segment.role] || segment.role || 'Сегмент';
      const name = segment.file_name || segment.source_audio_id || 'источник';
      const start = Number(segment.start_sec).toFixed(3);
      const end = Number(segment.end_sec).toFixed(3);
      item.textContent = `${{role}}: ${{name}} · ${{start}}–${{end}} с`;
      list.appendChild(item);
    }}
    planEl.appendChild(list);
    for (const warning of plan.warnings || []) {{
      const note = document.createElement('div');
      note.className = 'warning';
      note.textContent = warning;
      planEl.appendChild(note);
    }}
  }}

  async function play(mode) {{
    const contextSeconds = Number(contextInput.value);
    statusEl.textContent = mode === 'context' ? 'Готовим контекст…' : 'Готовим клип…';
    try {{
      const response = await fetch(`/api/targets/${{encodeURIComponent(clipId)}}/playback-plan`, {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{
          mode,
          context_sec: contextSeconds,
          segments: collectSegments()
        }})
      }});
      const data = await response.json();
      if (!response.ok) {{
        throw new Error(data.error || 'Не удалось подготовить предпрослушивание');
      }}
      renderPlan(data);
      statusEl.textContent = `Длительность предпрослушивания: ${{Number(data.duration_sec).toFixed(3)}} с`;
      player.src = data.audio_url;
      player.load();
      try {{
        await player.play();
      }} catch (playError) {{
        statusEl.textContent += ' · Нажмите ▶ в плеере для запуска.';
      }}
    }} catch (error) {{
      statusEl.textContent = error.message || String(error);
    }}
  }}

  for (const [id, mode] of [['play-clip', 'clip'], ['play-context', 'context']]) {{
    const link = document.getElementById(id);
    if (link) {{
      link.addEventListener('click', (event) => {{
        event.preventDefault();
        play(mode);
      }});
    }}
  }}

  player.addEventListener('error', () => {{
    statusEl.textContent = 'Не удалось воспроизвести подготовленный WAV.';
  }});

  if (manualMode && segmentBody) {{
    const firstRow = getRows()[0];
    if (firstRow) setActiveManualRow(firstRow);
    segmentBody.addEventListener('focusin', (event) => {{
      const row = event.target.closest('.segment-editor-row');
      if (row) setActiveManualRow(row);
    }});
    segmentBody.addEventListener('change', (event) => {{
      const target = event.target;
      if (!(target instanceof HTMLElement) || target.dataset.field !== 'source') return;
      const row = target.closest('.segment-editor-row');
      if (!row) return;
      updateManualRowSource(row, target.value || '');
      setActiveManualRow(row);
    }});
    segmentBody.addEventListener('click', (event) => {{
      const target = event.target;
      if (!(target instanceof HTMLElement)) return;
      const removeButton = target.closest('[data-remove-segment]');
      if (!removeButton) return;
      const row = removeButton.closest('.segment-editor-row');
      if (row) row.remove();
      if (getRows().length === 0) {{
        const replacement = createManualRow({{}});
        segmentBody.appendChild(replacement);
        setActiveManualRow(replacement);
      }}
      reindexManualRows();
    }});
    const addSegmentButton = document.getElementById('add-segment');
    if (addSegmentButton) {{
      addSegmentButton.addEventListener('click', () => {{
        const locatorPartEl = document.getElementById('locator-part');
        const currentRows = getRows();
        const lastRow = currentRows[currentRows.length - 1] || null;
        const defaultSource = (locatorPartEl && locatorPartEl.value)
          || (lastRow ? lastRow.dataset.sourceAudioId : '')
          || (manualParts[0] ? manualParts[0].source_audio_id : '');
        const row = createManualRow({{source_audio_id: defaultSource}});
        segmentBody.appendChild(row);
        reindexManualRows();
        setActiveManualRow(row);
      }});
    }}
  }}

  const locatorPart = document.getElementById('locator-part');
  const locatorStart = document.getElementById('locator-start');
  const locatorDuration = document.getElementById('locator-duration');
  const locatorPlayer = document.getElementById('locator-player');
  const locatorStatus = document.getElementById('locator-status');
  const playLocatorButton = document.getElementById('play-locator');
  const markStartButton = document.getElementById('mark-start');
  const markEndButton = document.getElementById('mark-end');

  function clampLocatorStart() {{
    if (!locatorPart || !locatorStart) return;
    const duration = manualPartDuration(locatorPart.value);
    const value = Number(locatorStart.value);
    if (duration > 0) {{
      locatorStart.max = Math.max(0, duration - 0.05).toFixed(6);
      if (Number.isFinite(value)) {{
        locatorStart.value = Math.max(0, Math.min(value, Math.max(0, duration - 0.05))).toFixed(3);
      }}
    }}
  }}

  async function playLocatorWindow() {{
    if (!locatorPart || !locatorStart || !locatorDuration || !locatorPlayer || !locatorStatus) return;
    const sourceId = locatorPart.value || '';
    const sourceDuration = manualPartDuration(sourceId);
    if (!sourceId || sourceDuration <= 0) {{
      locatorStatus.textContent = 'У выбранной части записи нет доступной длительности.';
      return;
    }}
    let start = Number(locatorStart.value);
    if (!Number.isFinite(start)) start = 0;
    start = Math.max(0, Math.min(start, Math.max(0, sourceDuration - 0.05)));
    let length = Number(locatorDuration.value);
    if (!Number.isFinite(length) || length <= 0) length = 20;
    length = Math.max(0.1, Math.min(length, Math.max(0.1, Math.min(60, sourceDuration - start))));
    const end = Math.min(sourceDuration, start + length);
    locatorStart.value = start.toFixed(3);
    locatorDuration.value = (end - start).toFixed(3);
    locatorStatus.textContent = 'Готовим окно…';
    try {{
      const response = await fetch(`/api/targets/${{encodeURIComponent(clipId)}}/playback-plan`, {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{
          mode: 'clip',
          context_sec: 0,
          segments: [{{source_audio_id: sourceId, start_sec: start, end_sec: end}}]
        }})
      }});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Не удалось подготовить окно');
      const resolved = (data.source_segments && data.source_segments[0]) || {{}};
      locatorWindow = {{
        source_audio_id: resolved.source_audio_id || sourceId,
        start_sec: Number(resolved.start_sec ?? start),
        end_sec: Number(resolved.end_sec ?? end)
      }};
      locatorPlayer.src = data.audio_url;
      locatorPlayer.load();
      locatorStatus.textContent = `Окно: ${{locatorWindow.start_sec.toFixed(3)}}–${{locatorWindow.end_sec.toFixed(3)}} с`;
      try {{
        await locatorPlayer.play();
      }} catch (_) {{
        locatorStatus.textContent += ' · Нажмите ▶ в плеере для запуска.';
      }}
    }} catch (error) {{
      locatorStatus.textContent = error.message || String(error);
    }}
  }}

  function markManualBoundary(field) {{
    if (!locatorWindow || !locatorPlayer || !locatorPlayer.src || !locatorStatus) {{
      if (locatorStatus) locatorStatus.textContent = 'Сначала прослушайте окно, затем отметьте границу.';
      return;
    }}
    const sourceDuration = manualPartDuration(locatorWindow.source_audio_id);
    let absolute = locatorWindow.start_sec + Number(locatorPlayer.currentTime || 0);
    if (sourceDuration > 0) absolute = Math.max(0, Math.min(absolute, sourceDuration));
    const row = ensureManualRow();
    const sourceSelect = row.querySelector('[data-field="source"]');
    if (sourceSelect) {{
      sourceSelect.value = locatorWindow.source_audio_id;
      updateManualRowSource(row, locatorWindow.source_audio_id);
    }}
    const input = row.querySelector(`[data-field="${{field}}"]`);
    if (input) input.value = absolute.toFixed(3);
    setActiveManualRow(row);
    locatorStatus.textContent = field === 'start'
      ? `Начало: ${{absolute.toFixed(3)}} с`
      : `Конец: ${{absolute.toFixed(3)}} с`;
  }}

  if (manualMode && locatorPart) {{
    clampLocatorStart();
    locatorPart.addEventListener('change', () => {{
      clampLocatorStart();
      locatorWindow = null;
    }});
    if (playLocatorButton) playLocatorButton.addEventListener('click', () => {{ void playLocatorWindow(); }});
    if (markStartButton) markStartButton.addEventListener('click', () => markManualBoundary('start'));
    if (markEndButton) markEndButton.addEventListener('click', () => markManualBoundary('end'));
  }}

  function normalizedLabel(value) {{
    return String(value || '')
      .normalize('NFKC')
      .toLocaleLowerCase()
      .replace(/ё/g, 'е')
      .replace(/\\s+/g, ' ')
      .trim();
  }}

  const actorRoleKeys = new Map();
  const roleActorIds = new Map();
  for (const link of castLinks) {{
    const actorId = link.actor_id || '';
    const roleKey = link.role_key || '';
    if (!actorId || !roleKey) continue;
    if (!actorRoleKeys.has(actorId)) actorRoleKeys.set(actorId, new Set());
    actorRoleKeys.get(actorId).add(roleKey);
    if (!roleActorIds.has(roleKey)) roleActorIds.set(roleKey, new Set());
    roleActorIds.get(roleKey).add(actorId);
  }}

  const roleItems = [{{ value: '', name: '', normalizedName: '', meta: 'Роль не выбрана', searchText: normalizedLabel('роль не указана'), baseOrder: -1 }}];
  for (const [index, item] of castRoleOptions.entries()) {{
    const name = item.name || item.display_name || '';
    const isSaved = Boolean(item.role_id);
    const origin = isSaved
      ? (item.origin === 'cast' ? 'Сохранённая роль · из каста' : 'Сохранённая роль')
      : 'Из каста';
    const count = !isSaved && item.candidate_count ? ` (${{item.candidate_count}})` : '';
    const metaParts = [`${{origin}}${{count}}`];
    roleItems.push({{
      value: item.value || '',
      name: name,
      normalizedName: item.normalized_name || normalizedLabel(name),
      meta: metaParts.join(' · '),
      searchText: normalizedLabel(`${{name}} ${{origin}}`),
      baseOrder: index
    }});
  }}

  const actorItems = [{{ value: '', name: '', meta: 'Актёр не подтверждён', searchText: normalizedLabel('актер не подтвержден') }}];
  for (const actor of castActorOptions) {{
    const name = actor.display_name || '';
    const count = typeof actor.credit_count === 'number' ? `Кредитов: ${{actor.credit_count}}` : 'Актёр каста';
    const meta = actor.source_priority ? `Основной состав · ${{count}}` : count;
    actorItems.push({{
      value: actor.actor_id || '',
      name: name,
      meta: meta,
      searchText: normalizedLabel(name)
    }});
  }}

  function sortRoleItems() {{
    const empty = roleItems[0];
    const rest = roleItems.slice(1);
    const pinOrder = new Map(pinnedRoleKeys.map((key, index) => [key, index]));
    rest.sort((left, right) => {{
      const leftPinned = pinOrder.has(left.normalizedName);
      const rightPinned = pinOrder.has(right.normalizedName);
      if (leftPinned && rightPinned) {{
        return pinOrder.get(left.normalizedName) - pinOrder.get(right.normalizedName)
          || left.baseOrder - right.baseOrder;
      }}
      if (leftPinned !== rightPinned) return leftPinned ? -1 : 1;
      return left.baseOrder - right.baseOrder;
    }});
    roleItems.length = 0;
    roleItems.push(empty, ...rest);
  }}

  sortRoleItems();

  let activeRoleKey = '';
  let activeActorId = '';
  let roleListQuery = '';

  function visibleRoleItems() {{
    if (!activeActorId) return roleItems;
    const allowed = actorRoleKeys.get(activeActorId) || new Set();
    return roleItems.filter((item) => !item.value || allowed.has(item.normalizedName));
  }}

  function visibleActorItems() {{
    if (!activeRoleKey) return actorItems;
    const allowed = roleActorIds.get(activeRoleKey) || new Set();
    return actorItems.filter((item) => !item.value || allowed.has(item.value));
  }}

  let roleCommittedValue = roleValue ? roleValue.value : '';
  let roleCommittedLabel = roleSearch ? roleSearch.value : '';
  let roleCommittedMeta = roleSelectedMeta ? roleSelectedMeta.textContent : 'Роль не выбрана';
  let roleCommittedItem = roleItems.find((item) => item.value === roleCommittedValue) || null;
  if (roleCommittedValue && !roleCommittedItem) {{
    roleCommittedItem = {{
      value: roleCommittedValue,
      name: roleCommittedLabel || roleCommittedValue,
      normalizedName: normalizedLabel(roleCommittedLabel || roleCommittedValue),
      meta: roleCommittedMeta || 'Текущее значение',
      searchText: normalizedLabel(`${{roleCommittedLabel}} ${{roleCommittedValue}}`),
      baseOrder: roleItems.length
    }};
    roleItems.push(roleCommittedItem);
  }}
  if (!roleCommittedValue) roleCommittedItem = roleItems[0];

  let actorCommittedValue = actorValue ? actorValue.value : '';
  let actorCommittedLabel = actorSearch ? actorSearch.value : '';
  let actorCommittedMeta = actorSelectedMeta ? actorSelectedMeta.textContent : 'Актёр не подтверждён';
  let actorCommittedItem = actorItems.find((item) => item.value === actorCommittedValue) || null;
  if (actorCommittedValue && !actorCommittedItem) {{
    actorCommittedItem = {{
      value: actorCommittedValue,
      name: actorCommittedLabel || actorCommittedValue,
      meta: actorCommittedMeta || 'Текущее значение',
      searchText: normalizedLabel(`${{actorCommittedLabel}} ${{actorCommittedValue}}`)
    }};
    actorItems.push(actorCommittedItem);
  }}
  if (!actorCommittedValue) actorCommittedItem = actorItems[0];
  activeRoleKey = roleCommittedItem ? roleCommittedItem.normalizedName || '' : '';
  activeActorId = actorCommittedValue || '';

  function appendComboboxOption(listbox, item, selectedValue, onSelect, pinHandler) {{
    const wrapper = document.createElement('div');
    wrapper.className = 'combobox-option';
    wrapper.setAttribute('role', 'option');
    if (item.value === selectedValue) wrapper.classList.add('active');
    const mainButton = document.createElement('button');
    mainButton.type = 'button';
    mainButton.className = 'combobox-option-main';
    const title = document.createElement('span');
    title.textContent = item.value ? item.name : '— не выбрано —';
    mainButton.appendChild(title);
    if (item.meta) {{
      const meta = document.createElement('span');
      meta.className = 'combobox-meta';
      meta.textContent = item.meta;
      mainButton.appendChild(meta);
    }}
    mainButton.addEventListener('click', () => onSelect(item));
    wrapper.appendChild(mainButton);
    if (pinHandler && item.value) {{
      const isPinned = pinnedRoleKeys.includes(item.normalizedName);
      const pinButton = document.createElement('button');
      pinButton.type = 'button';
      pinButton.className = 'combobox-pin';
      pinButton.textContent = isPinned ? '★' : '☆';
      pinButton.setAttribute('aria-pressed', isPinned ? 'true' : 'false');
      pinButton.setAttribute('aria-label', isPinned ? 'Открепить роль' : 'Закрепить роль');
      pinButton.title = isPinned ? 'Открепить роль' : 'Закрепить роль';
      pinButton.addEventListener('click', (event) => {{
        event.preventDefault();
        event.stopPropagation();
        pinHandler(item);
      }});
      wrapper.appendChild(pinButton);
    }}
    listbox.appendChild(wrapper);
  }}

  function renderComboboxList(
    listbox,
    items,
    query,
    selectedValue,
    onSelect,
    pinHandler,
    contextEmptyMessage
  ) {{
    if (!listbox) return;
    listbox.replaceChildren();
    const normalizedQuery = normalizedLabel(query);
    const matches = items.filter((item) => !normalizedQuery || item.searchText.includes(normalizedQuery));
    if (!matches.length) {{
      const empty = document.createElement('div');
      empty.className = 'combobox-empty';
      empty.textContent = 'Ничего не найдено';
      listbox.appendChild(empty);
      return;
    }}
    for (const item of matches) appendComboboxOption(listbox, item, selectedValue, onSelect, pinHandler);
    if (contextEmptyMessage && !matches.some((item) => Boolean(item.value))) {{
      const note = document.createElement('div');
      note.className = 'combobox-empty';
      note.textContent = contextEmptyMessage;
      listbox.appendChild(note);
    }}
  }}

  function closeList(listbox, input) {{
    if (listbox) listbox.hidden = true;
    if (input) input.setAttribute('aria-expanded', 'false');
  }}

  function openList(listbox, input) {{
    if (listbox) listbox.hidden = false;
    if (input) input.setAttribute('aria-expanded', 'true');
  }}

  function moveActiveOption(listbox, delta) {{
    if (!listbox) return;
    const options = Array.from(listbox.querySelectorAll('.combobox-option'));
    if (!options.length) return;
    let index = options.findIndex((option) => option.classList.contains('active'));
    index = index < 0 ? (delta > 0 ? 0 : options.length - 1) : index + delta;
    index = Math.max(0, Math.min(options.length - 1, index));
    options.forEach((option) => option.classList.remove('active'));
    options[index].classList.add('active');
    options[index].scrollIntoView({{ block: 'nearest' }});
  }}

  function restoreRoleInput() {{
    if (!roleSearch) return;
    roleSearch.value = roleCommittedValue ? roleCommittedLabel : '';
    if (roleSelectedMeta) {{
      roleSelectedMeta.textContent = roleCommittedValue
        ? (roleCommittedItem ? roleCommittedItem.meta : roleCommittedMeta)
        : 'Роль не выбрана';
    }}
  }}

  function restoreActorInput() {{
    if (!actorSearch) return;
    actorSearch.value = actorCommittedValue ? actorCommittedLabel : '';
    if (actorSelectedMeta) {{
      actorSelectedMeta.textContent = actorCommittedValue
        ? (actorCommittedItem ? actorCommittedItem.meta : actorCommittedMeta)
        : 'Актёр не подтверждён';
    }}
  }}

  function uniqueActorCandidate(items) {{
    const byActor = new Map();
    for (const item of items || []) {{
      const actorId = item.actor_id || '';
      if (!actorId) continue;
      if (!byActor.has(actorId)) byActor.set(actorId, item);
    }}
    return byActor.size === 1 ? Array.from(byActor.values())[0] : null;
  }}

  function renderCandidateList(items, emptyMessage, preferredActorId = '') {{
    if (!castCandidatesEl) return null;
    const checked = castCandidatesEl.querySelector('input[name="cast_credit_id"]:checked');
    const currentCredit = checked ? checked.value : '';
    const candidateItems = items || [];
    const currentCandidate = candidateItems.find((item) =>
      Boolean(currentCredit && item.cast_credit_id === currentCredit)
    ) || null;
    let autoCandidate = null;
    if (!currentCandidate) {{
      autoCandidate = preferredActorId
        ? candidateItems.find((item) => item.actor_id === preferredActorId) || null
        : uniqueActorCandidate(candidateItems);
    }}
    const checkedCreditId = currentCandidate
      ? currentCandidate.cast_credit_id
      : (autoCandidate ? autoCandidate.cast_credit_id : '');
    castCandidatesEl.replaceChildren();
    const legend = document.createElement('legend');
    legend.textContent = 'Кандидаты из каста';
    castCandidatesEl.appendChild(legend);

    function appendCandidate(creditId, actorId, actorName, title, meta, isChecked) {{
      const label = document.createElement('label');
      label.className = 'candidate-option';
      const input = document.createElement('input');
      input.type = 'radio';
      input.name = 'cast_credit_id';
      input.setAttribute('form', 'boundary-form');
      input.value = creditId;
      input.checked = isChecked;
      if (actorId) input.dataset.actorId = actorId;
      if (actorName) input.dataset.actorName = actorName;
      if (meta) input.dataset.provenance = meta;
      const content = document.createElement('span');
      const strong = document.createElement('strong');
      strong.textContent = title;
      content.appendChild(strong);
      if (meta) {{
        const metaEl = document.createElement('span');
        metaEl.className = 'candidate-meta';
        metaEl.textContent = meta;
        content.appendChild(metaEl);
      }}
      label.appendChild(input);
      label.appendChild(content);
      castCandidatesEl.appendChild(label);
    }}

    appendCandidate('', '', '', 'Без кредита каста', '', !checkedCreditId);
    for (const item of candidateItems) {{
      const creditId = item.cast_credit_id || '';
      const isChecked = Boolean(checkedCreditId && creditId === checkedCreditId);
      appendCandidate(
        creditId,
        item.actor_id || '',
        item.actor_name || item.credited_person || '',
        `${{item.actor_name || item.credited_person || ''}} — ${{item.clean_label || ''}}`,
        `${{item.provenance || ''}} · исходно: ${{item.raw_item || ''}}`,
        isChecked
      );
    }}
    if (!candidateItems.length) {{
      const note = document.createElement('p');
      note.className = 'picker-hint';
      note.textContent = emptyMessage || 'Совпадений в касте нет. Актёра можно подтвердить вручную или оставить неизвестным.';
      castCandidatesEl.appendChild(note);
    }}
    return autoCandidate;
  }}

  function applyActorToCreditState() {{
    if (!castCandidatesEl) return;
    const checked = castCandidatesEl.querySelector('input[name="cast_credit_id"]:checked');
    if (checked && checked.value && checked.dataset.actorId !== actorCommittedValue) {{
      const empty = castCandidatesEl.querySelector('input[name="cast_credit_id"][value=""]');
      if (empty) empty.checked = true;
      if (candidateStatus) {{
        candidateStatus.textContent = actorCommittedValue
          ? 'Выбран другой актёр: кредит каста снят.'
          : 'Актёр не подтверждён: кредит каста снят.';
      }}
    }}
  }}

  function clearRoleSelection() {{
    roleCommittedItem = roleItems[0];
    roleCommittedValue = '';
    roleCommittedLabel = '';
    roleCommittedMeta = 'Роль не выбрана';
    activeRoleKey = '';
    if (roleValue) roleValue.value = '';
    if (roleSearch) roleSearch.value = '';
    if (roleSelectedMeta) roleSelectedMeta.textContent = 'Роль не выбрана';
    renderCandidateList([], 'Выберите роль, чтобы увидеть кандидатов из каста.');
    if (candidateStatus) candidateStatus.textContent = '';
    closeList(roleListbox, roleSearch);
  }}

  function clearActorSelection() {{
    actorCommittedItem = actorItems[0];
    actorCommittedValue = '';
    actorCommittedLabel = '';
    actorCommittedMeta = 'Актёр не подтверждён';
    activeActorId = '';
    if (actorValue) actorValue.value = '';
    if (actorSearch) actorSearch.value = '';
    if (actorSelectedMeta) actorSelectedMeta.textContent = 'Актёр не подтверждён';
    closeList(actorListbox, actorSearch);
  }}

  function commitActor(item, fromCredit) {{
    actorCommittedItem = item;
    actorCommittedValue = item.value;
    actorCommittedLabel = item.name;
    actorCommittedMeta = item.meta;
    activeActorId = item.value;
    if (actorValue) actorValue.value = item.value;
    if (actorSearch) actorSearch.value = item.value ? item.name : '';
    if (actorSelectedMeta) actorSelectedMeta.textContent = item.value ? 'Актёр подтверждён' : 'Актёр не подтверждён';
    closeList(actorListbox, actorSearch);
    if (!fromCredit) applyActorToCreditState();
    if (activeActorId && activeRoleKey) {{
      const actorRoles = actorRoleKeys.get(activeActorId) || new Set();
      if (!actorRoles.has(activeRoleKey)) clearRoleSelection();
    }}
  }}

  function commitActorById(actorId, actorName) {{
    let item = actorItems.find((candidate) => candidate.value === actorId);
    if (!item && actorId) {{
      item = {{
        value: actorId,
        name: actorName || actorId,
        meta: 'Подтверждён по кредиту каста',
        searchText: normalizedLabel(`${{actorName}} ${{actorId}}`)
      }};
      actorItems.push(item);
    }}
    if (item) commitActor(item, true);
  }}

  function loadCandidatesForRole(roleValueText, preferredActorId = '') {{
    if (!roleValueText) {{
      renderCandidateList([], 'Выберите роль, чтобы увидеть кандидатов из каста.');
      if (candidateStatus) candidateStatus.textContent = '';
      return;
    }}
    if (roleValueText.startsWith('role:')) {{
      fetchCandidates({{ role_id: roleValueText.slice('role:'.length) }}, preferredActorId);
    }} else if (roleValueText.startsWith('cast:')) {{
      fetchCandidates({{ role_key: roleValueText.slice('cast:'.length) }}, preferredActorId);
    }} else {{
      fetchCandidates({{ role_name: roleValueText }}, preferredActorId);
    }}
  }}

  function commitRole(item) {{
    roleCommittedItem = item;
    roleCommittedValue = item.value;
    roleCommittedLabel = item.value ? item.name : '';
    roleCommittedMeta = item.meta;
    activeRoleKey = item.normalizedName || '';
    if (roleValue) roleValue.value = item.value;
    if (roleSearch) roleSearch.value = roleCommittedLabel;
    if (roleSelectedMeta) roleSelectedMeta.textContent = item.value ? item.meta : 'Роль не выбрана';
    closeList(roleListbox, roleSearch);
    let preferredActorId = '';
    if (activeRoleKey && activeActorId) {{
      const roleActors = roleActorIds.get(activeRoleKey) || new Set();
      if (!roleActors.has(activeActorId)) {{
        clearActorSelection();
      }} else {{
        preferredActorId = activeActorId;
      }}
    }}
    loadCandidatesForRole(item.value, preferredActorId);
  }}

  async function toggleRolePin(item) {{
    if (!item.normalizedName) return;
    const willPin = !pinnedRoleKeys.includes(item.normalizedName);
    try {{
      const response = await fetch('/api/role-pins', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{role_key: item.normalizedName, pinned: willPin}})
      }});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Не удалось изменить закрепление роли');
      pinnedRoleKeys = data.pinned_roles || [];
      sortRoleItems();
      if (candidateStatus) {{
        candidateStatus.textContent = willPin
          ? `Роль закреплена: ${{item.name}}`
          : `Роль откреплена: ${{item.name}}`;
      }}
      renderComboboxList(
        roleListbox,
        visibleRoleItems(),
        roleListQuery,
        roleCommittedValue,
        commitRole,
        toggleRolePin,
        activeActorId ? 'У выбранного актёра нет ролей в касте.' : ''
      );
      openList(roleListbox, roleSearch);
    }} catch (error) {{
      if (candidateStatus) candidateStatus.textContent = error.message || String(error);
    }}
  }}

  async function fetchCandidates(params, preferredActorId = '') {{
    if (!candidateStatus) return;
    candidateStatus.textContent = 'Ищем кандидатов в касте…';
    try {{
      const response = await fetch(`/api/cast/candidates?${{new URLSearchParams(params).toString()}}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Не удалось получить кандидатов каста');
      const items = data.items || [];
      const autoVerified = renderCandidateList(items, undefined, preferredActorId);
      if (autoVerified) {{
        commitActorById(autoVerified.actor_id || '', autoVerified.actor_name || autoVerified.credited_person || '');
        candidateStatus.textContent = `Актёр подтверждён по касту: ${{autoVerified.actor_name || autoVerified.credited_person || ''}}${{autoVerified.provenance ? ' · ' + autoVerified.provenance : ''}}`;
      }} else {{
        candidateStatus.textContent = items.length
          ? `Кандидатов: ${{items.length}}. Выберите кредит для подтверждения актёра.`
          : '';
      }}
    }} catch (error) {{
      renderCandidateList([], error.message || String(error));
      candidateStatus.textContent = error.message || String(error);
    }}
  }}

  function showRoleList(query) {{
    roleListQuery = query || '';
    renderComboboxList(
      roleListbox,
      visibleRoleItems(),
      roleListQuery,
      roleCommittedValue,
      commitRole,
      toggleRolePin,
      activeActorId ? 'У выбранного актёра нет ролей в касте.' : ''
    );
  }}

  function showActorList(query) {{
    renderComboboxList(
      actorListbox,
      visibleActorItems(),
      query || '',
      actorCommittedValue,
      (item) => commitActor(item, false),
      null,
      activeRoleKey ? 'Для выбранной роли нет актёров в касте.' : ''
    );
  }}

  if (roleCombobox && roleSearch && roleListbox) {{
    roleSearch.addEventListener('focus', () => {{
      showRoleList('');
      openList(roleListbox, roleSearch);
      roleSearch.select();
    }});
    roleSearch.addEventListener('click', () => {{
      if (roleListbox.hidden) {{
        showRoleList('');
        openList(roleListbox, roleSearch);
      }}
    }});
    roleSearch.addEventListener('input', () => {{
      showRoleList(roleSearch.value);
      openList(roleListbox, roleSearch);
    }});
    roleSearch.addEventListener('blur', () => {{
      setTimeout(() => {{
        if (!roleCombobox.contains(document.activeElement)) {{
          closeList(roleListbox, roleSearch);
          restoreRoleInput();
        }}
      }}, 120);
    }});
    roleSearch.addEventListener('keydown', (event) => {{
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {{
        event.preventDefault();
        if (roleListbox.hidden) {{
          showRoleList('');
          openList(roleListbox, roleSearch);
        }}
        moveActiveOption(roleListbox, event.key === 'ArrowDown' ? 1 : -1);
      }} else if (event.key === 'Enter') {{
        event.preventDefault();
        if (!roleListbox.hidden) {{
          const active = roleListbox.querySelector('.combobox-option.active') || roleListbox.querySelector('.combobox-option');
          if (active) active.click();
        }}
      }} else if (event.key === 'Escape') {{
        event.preventDefault();
        closeList(roleListbox, roleSearch);
        restoreRoleInput();
      }}
    }});
    roleListbox.addEventListener('mousedown', (event) => event.preventDefault());
    if (roleToggle) {{
      roleToggle.addEventListener('mousedown', (event) => event.preventDefault());
      roleToggle.addEventListener('click', () => {{
        roleSearch.focus();
        showRoleList('');
        openList(roleListbox, roleSearch);
      }});
    }}
  }}

  if (actorCombobox && actorSearch && actorListbox) {{
    actorSearch.addEventListener('focus', () => {{
      showActorList('');
      openList(actorListbox, actorSearch);
      actorSearch.select();
    }});
    actorSearch.addEventListener('click', () => {{
      if (actorListbox.hidden) {{
        showActorList('');
        openList(actorListbox, actorSearch);
      }}
    }});
    actorSearch.addEventListener('input', () => {{
      showActorList(actorSearch.value);
      openList(actorListbox, actorSearch);
    }});
    actorSearch.addEventListener('blur', () => {{
      setTimeout(() => {{
        if (!actorCombobox.contains(document.activeElement)) {{
          closeList(actorListbox, actorSearch);
          restoreActorInput();
        }}
      }}, 120);
    }});
    actorSearch.addEventListener('keydown', (event) => {{
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {{
        event.preventDefault();
        if (actorListbox.hidden) {{
          showActorList('');
          openList(actorListbox, actorSearch);
        }}
        moveActiveOption(actorListbox, event.key === 'ArrowDown' ? 1 : -1);
      }} else if (event.key === 'Enter') {{
        event.preventDefault();
        if (!actorListbox.hidden) {{
          const active = actorListbox.querySelector('.combobox-option.active') || actorListbox.querySelector('.combobox-option');
          if (active) active.click();
        }}
      }} else if (event.key === 'Escape') {{
        event.preventDefault();
        closeList(actorListbox, actorSearch);
        restoreActorInput();
      }}
    }});
    actorListbox.addEventListener('mousedown', (event) => event.preventDefault());
    if (actorToggle) {{
      actorToggle.addEventListener('mousedown', (event) => event.preventDefault());
      actorToggle.addEventListener('click', () => {{
        actorSearch.focus();
        showActorList('');
        openList(actorListbox, actorSearch);
      }});
    }}
  }}

  if (castCandidatesEl) {{
    castCandidatesEl.addEventListener('change', (event) => {{
      const input = event.target;
      if (!(input instanceof HTMLInputElement) || input.name !== 'cast_credit_id') return;
      if (!input.value) {{
        candidateStatus.textContent = 'Кредит каста не используется.';
        return;
      }}
      const actorId = input.dataset.actorId || '';
      if (actorId) commitActorById(actorId, input.dataset.actorName || '');
      if (candidateStatus) {{
        candidateStatus.textContent = `Подтверждён актёр по кредиту: ${{input.dataset.actorName || ''}}${{input.dataset.provenance ? ' · ' + input.dataset.provenance : ''}}`;
      }}
    }});
  }}
}});
</script>
"""
    locator_html = ""
    if manual_mode:
        if not parts:
            locator_html = f"""
<div class="panel" id="manual-locator">
  <h3>Поиск фрагмента в аудио</h3>
  <p class="warning">Для записи не зарегистрированы доступные части MP3.</p>
</div>
"""
        else:
            suggested = manual_locator.get("suggested_window") or {}
            suggested_source_id = str(suggested.get("source_audio_id") or "")
            selected_source_id = suggested_source_id
            if selected_source_id not in parts_by_id:
                selected_source_id = next(
                    (
                        str(part["source_audio_id"])
                        for part in parts
                        if part.get("availability") == "available"
                    ),
                    str(parts[0]["source_audio_id"]),
                )
            selected_part = parts_by_id.get(selected_source_id, {})
            selected_duration = selected_part.get("duration_seconds")
            try:
                suggested_start = float(suggested.get("start_sec") or 0.0)
                suggested_end = float(suggested.get("end_sec") or 0.0)
            except (TypeError, ValueError):
                suggested_start = 0.0
                suggested_end = 0.0
            if suggested_source_id != selected_source_id:
                suggested_start = 0.0
                suggested_end = 0.0
            locator_length = (
                suggested_end - suggested_start
                if suggested_end > suggested_start
                else 20.0
            )
            locator_length = max(1.0, min(60.0, locator_length))
            if (
                isinstance(selected_duration, (int, float))
                and math.isfinite(float(selected_duration))
                and float(selected_duration) > 0
            ):
                suggested_start = max(
                    0.0,
                    min(suggested_start, max(0.0, float(selected_duration) - 0.05)),
                )
                locator_length = min(
                    locator_length,
                    max(1.0, float(selected_duration) - suggested_start),
                )
            locator_options = []
            for part in parts:
                part_id = str(part["source_audio_id"])
                label = str(part.get("file_name") or part_id)
                if part.get("duration_seconds") is not None:
                    label += f" · {_format_seconds(part.get('duration_seconds'))}"
                if part.get("availability") and part["availability"] != "available":
                    label += f" · {part['availability']}"
                selected_attr = " selected" if part_id == selected_source_id else ""
                locator_options.append(
                    f'<option value="{_esc(part_id)}"{selected_attr}>{_esc(label)}</option>'
                )
            hint_parts = []
            for label, neighbour in (
                ("Предыдущая привязанная цель", manual_locator.get("previous")),
                ("Следующая привязанная цель", manual_locator.get("next")),
            ):
                if isinstance(neighbour, dict):
                    hint_parts.append(
                        f"{label}: <span class=\"mono\">{_esc(neighbour.get('target_id') or neighbour.get('clip_id') or '')}</span> "
                        f"({_esc(_format_seconds(neighbour.get('start_sec')))}–"
                        f"{_esc(_format_seconds(neighbour.get('end_sec')))})"
                    )
            neighbour_hint = (
                '<p class="muted">' + " · ".join(hint_parts) + "</p>"
                if hint_parts
                else '<p class="muted">Соседние привязанные цели пока не задают окно поиска.</p>'
            )
            locator_html = f"""
<div class="panel" id="manual-locator">
  <h3>Поиск фрагмента в аудио</h3>
  <p class="muted">Прослушайте окно 20–30 секунд, затем нажмите «Начало здесь» и «Конец здесь». Значения можно поправить в таблице ниже.</p>
  {neighbour_hint}
  <div class="filter-row">
    <div class="field">
      <label for="locator-part">Часть записи</label>
      <select id="locator-part">{''.join(locator_options)}</select>
    </div>
    <div class="field">
      <label for="locator-start">Начало окна, с</label>
      <input id="locator-start" type="number" min="0" step="any" value="{_esc(f'{suggested_start:.3f}')}">
    </div>
    <div class="field">
      <label for="locator-duration">Длина окна, с</label>
      <input id="locator-duration" type="number" min="1" max="60" step="any" value="{_esc(f'{locator_length:.3f}')}">
    </div>
    <button type="button" id="play-locator">Прослушать окно</button>
  </div>
  <audio id="locator-player" controls preload="none"></audio>
  <p id="locator-status" class="muted">Окно подготовлено по соседним привязанным целям; его можно изменить.</p>
  <div class="playback-controls">
    <button type="button" id="mark-start">Начало здесь</button>
    <button type="button" id="mark-end">Конец здесь</button>
  </div>
</div>
"""
    manual_hidden_inputs = (
        '<input type="hidden" name="segments_source" value="manual">'
        '<input type="hidden" name="manual_next" value="needs_manual">'
        if manual_mode
        else ""
    )
    current_proposal = detail.get("current_proposal")
    restore_link_html = ""
    if current_proposal and current_proposal.get("segments"):
        restore_label = (
            "Подставить границы предложения"
            if manual_mode
            else "Восстановить границы предложения"
        )
        restore_link_html = (
            f'<a class="button secondary" href="{restore_url}">{_esc(restore_label)}</a>'
        )
    mode_link_html = ""
    if manual_mode and normal_editor_url:
        mode_link_html = (
            f'<a class="button secondary" href="{_esc(normal_editor_url)}">Обычный редактор</a>'
        )
    elif not manual_mode and manual_url:
        mode_link_html = (
            f'<a class="button secondary" href="{_esc(manual_url)}">Перепривязать вручную</a>'
        )
    editor_title = (
        "Ручная привязка и предпрослушивание"
        if manual_mode
        else "Границы и предпрослушивание"
    )
    editor_hint = (
        "Добавьте один или несколько сегментов, задайте границы через локатор или числом и проверьте результат. Метки актёра и роли сохраняются вместе с ручной привязкой."
        if manual_mode
        else "Изменяйте начало и конец каждого сегмента. Кнопки прослушивания используют текущие значения полей, включая несохранённые правки."
    )
    save_label = "Сохранить ручную привязку" if manual_mode else "Сохранить"
    save_next_label = (
        "Сохранить и перейти к следующему не найденному"
        if manual_mode
        else "Сохранить и далее"
    )
    return f"""
<div class="panel" id="boundary-editor">
  <h2>{_esc(editor_title)}</h2>
  <p class="muted">{_esc(editor_hint)}</p>
  {locator_html}
  <form id="boundary-form" method="post" action="/targets/{quote(clip_id)}/review">
    <input id="segment-count" type="hidden" name="segment_count" value="{len(segments)}">
    {manual_hidden_inputs}
    {view_kind_input}
    {table_html}
    <div class="meta-flags">
      <input type="hidden" name="start_trimmed" value="0">
      <label><input type="checkbox" name="start_trimmed" value="1"{start_checked}> Начало обрезано (start_trimmed)</label>
      <input type="hidden" name="end_trimmed" value="0">
      <label><input type="checkbox" name="end_trimmed" value="1"{end_checked}> Конец обрезан (end_trimmed)</label>
    </div>
    <div class="playback-controls">
      <div class="field">
        <label for="context-seconds">Контекст до/после, с</label>
        <input id="context-seconds" type="number" min="0" max="{MAX_CONTEXT_SECONDS:g}" step="0.1" value="{DEFAULT_CONTEXT_SECONDS:g}">
      </div>
      <a id="play-clip" class="button secondary" href="{clip_url}">Прослушать клип</a>
      <a id="play-context" class="button secondary" href="{context_url}">Прослушать с контекстом</a>
      {restore_link_html}
      {mode_link_html}
    </div>
    <audio id="review-player" controls preload="none"></audio>
    <p id="playback-status" class="muted">Предпрослушивание использует текущие значения полей, включая несохранённые изменения.</p>
    <div id="playback-plan"></div>
    <div class="pager">
      <button type="submit" name="after" value="stay">{_esc(save_label)}</button>
      <button type="submit" name="after" value="next" data-preserve-scroll="1">{_esc(save_next_label)}</button>
      {skip_button}
    </div>
  </form>
</div>
{script}
"""


def _render_target(
    detail: dict[str, Any],
    notice: str | None = None,
    *,
    error: str | None = None,
    restore_proposal: bool = False,
    edited_segments: list[dict[str, Any]] | None = None,
    edited_trim_flags: tuple[bool, bool] | None = None,
    edited_labels: dict[str, Any] | None = None,
    edited_cast_candidates: list[dict[str, Any]] | None = None,
    view_target_kind: str | None = None,
    queue_state: _QueueViewState | None = None,
    force_manual: bool = False,
) -> bytes:
    clip = detail["clip"]
    section = detail["section"]
    target = detail["target"]
    neighbors = detail["neighbors"]
    proposal = detail["current_proposal"]
    review = detail["review"]
    queue_context = detail["queue"]
    if queue_state is None:
        queue_state = _QueueViewState(
            target_kind=_target_kind_filter(view_target_kind)
        )
    view_target_kind = queue_state.target_kind
    target_query = queue_state.query_params()
    manual_existing = bool(
        isinstance(review, dict)
        and review.get("segments_source") == "manual"
    )
    manual_mode = bool(
        clip["text_is_current"]
        and (
            force_manual
            or manual_existing
            or queue_context.get("needs_manual_link")
        )
    )
    manual_query = dict(target_query)
    manual_query["manual"] = "1"
    manual_url = f"/targets/{quote(clip['clip_id'])}"
    if manual_query:
        manual_url += "?" + urlencode(manual_query)
    normal_query = {
        key: value
        for key, value in target_query.items()
        if key not in ("manual", "restore")
    }
    normal_editor_url = f"/targets/{quote(clip['clip_id'])}"
    if normal_query:
        normal_editor_url += "?" + urlencode(normal_query)

    def target_url(clip_target_id: str) -> str:
        href = f"/targets/{quote(clip_target_id)}"
        if target_query:
            href += "?" + urlencode(target_query)
        return href

    view_kind_form_input = _queue_state_hidden_inputs(
        queue_state,
        include_scope=False,
        include_limit=False,
    )

    def navigation_button(label: str, target: str | None, *, primary: bool = False) -> str:
        classes = "button" if primary else "button secondary"
        if target:
            return f'<a class="{classes}" href="{target_url(target)}">{_esc(label)}</a>'
        return f'<span class="{classes} disabled-button">{_esc(label)}</span>'

    if queue_context["eligible"]:
        progress_text = (
            f"Позиция {queue_context['position']} из {queue_context['total']} · "
            f"проверено {queue_context['reviewed']} · осталось {queue_context['unreviewed']}"
        )
    else:
        progress_text = (
            f"Вне активной очереди · в очереди {queue_context['total']} · "
            f"проверено {queue_context['reviewed']}"
        )
    nav_html = f"""
<div class="review-nav">
  {navigation_button("← Предыдущая", queue_context.get("previous_clip_id"))}
  {navigation_button("Первый непроверенный", queue_context.get("first_unreviewed_clip_id"), primary=True)}
  {navigation_button("Следующая →", queue_context.get("next_clip_id"))}
  <span class="progress">{_esc(progress_text)}</span>
</div>
"""

    previous_html = ""
    if neighbors.get("previous"):
        previous = neighbors["previous"]
        previous_html = (
            f'<div class="muted">Предыдущий абзац · <span class="mono">{_esc(previous["paragraph_id"])}</span></div>'
            f'<div class="paragraph neighbor">{_esc(previous["display_text"])}</div>'
        )
    next_html = ""
    if neighbors.get("next"):
        following = neighbors["next"]
        next_html = (
            f'<div class="muted">Следующий абзац · <span class="mono">{_esc(following["paragraph_id"])}</span></div>'
            f'<div class="paragraph neighbor">{_esc(following["display_text"])}</div>'
        )

    badges = []
    if clip["latest_state"] == "found" and proposal and proposal["status"] == "found":
        badges.append(_badge("found", "ok"))
    elif clip["latest_state"] == "not_found":
        badges.append(_badge("not_found", "bad"))
    elif clip["latest_state"] == "absent":
        badges.append(_badge("absent from latest alignment", "bad"))
    if review:
        badges.append(_badge(f"reviewed r{review['review_revision']}", "ok"))
    else:
        badges.append(_badge("unreviewed", "neutral"))
    if manual_existing:
        badges.append(_badge("manual link", "info"))
    elif queue_context.get("needs_manual_link"):
        badges.append(_badge("needs manual link", "bad"))
    if queue_context.get("skipped"):
        badges.append(_badge("skipped", "warn"))
    if detail["proposal_changed"]:
        badges.append(_badge("proposal changed", "warn"))
    effective_start_trimmed = bool(
        review.get("start_trimmed") if review else (proposal and proposal.get("start_trimmed"))
    )
    effective_end_trimmed = bool(
        review.get("end_trimmed") if review else (proposal and proposal.get("end_trimmed"))
    )
    if effective_start_trimmed:
        badges.append(_badge("start trimmed", "info"))
    if effective_end_trimmed:
        badges.append(_badge("end trimmed", "info"))
    if proposal and len(proposal["segments"]) > 1:
        badges.append(_badge("cross-file", "info"))

    warnings = []
    if queue_context.get("skipped"):
        warnings.append(
            '<div class="warning">Цель пропущена и исключена из активной очереди. '
            "Проверка при пропуске не создаётся; цель можно вернуть в очередь.</div>"
        )
    if clip["latest_state"] == "not_found":
        if manual_existing:
            warnings.append(
                f'<div class="warning">Выравнивание не нашло цель: '
                f'<span class="mono">{_esc(proposal.get("reason") if proposal else "")}</span>. '
                "Сохранена ручная привязка; статус выравнивания остаётся not_found.</div>"
            )
        else:
            warnings.append(
                f'<div class="warning">Последнее выравнивание не нашло эту цель: '
                f'<span class="mono">{_esc(proposal.get("reason") if proposal else "")}</span>. '
                "Её можно привязать вручную ниже.</div>"
            )
    if clip["latest_state"] == "absent":
        if manual_existing:
            warnings.append(
                '<div class="warning">Цель отсутствует в последнем импортированном '
                "выравнивании для её раздела. Ручная привязка сохранена.</div>"
            )
        else:
            warnings.append(
                '<div class="warning">Цель отсутствует в последнем импортированном выравнивании для '
                "её раздела. Её можно привязать вручную ниже.</div>"
            )
    if detail["proposal_changed"]:
        changed = ", ".join(detail["changed_fields"])
        warnings.append(
            '<div class="warning"><strong>Предложение изменилось.</strong> '
            f'Изменённые поля: <span class="mono">{_esc(changed)}</span>. '
            "Сохранённая проверка не перезаписана; ниже показаны оба предложения.</div>"
        )

    proposal_body = ""
    if proposal:
        proposal_segments = []
        for segment in proposal["segment_details"]:
            proposal_segments.append(segment)
        proposal_body = f"""
<div class="panel">
  <h2>Текущее предложение</h2>
  <p><span class="mono">{_esc(proposal['proposal_id'])}</span> · status={_esc(proposal['status'])}
  {(' · reason=' + _esc(proposal['reason'])) if proposal.get('reason') else ''}</p>
  {_render_segment_table(proposal_segments, raw_segments=proposal['raw_segments'])}
  <p class="muted">Флаги: start_trimmed={str(proposal['start_trimmed']).lower()}, end_trimmed={str(proposal['end_trimmed']).lower()}. Запуск: <span class="mono">{_esc(proposal['last_alignment_run_id'])}</span></p>
</div>
"""

    editor_html = ""
    sidebar_html = ""
    normal_editor = bool(
        not manual_mode
        and queue_context["eligible"]
        and proposal
        and proposal["status"] == "found"
    )
    if normal_editor or manual_mode:
        if edited_segments is not None:
            editable_segments = edited_segments
        elif manual_mode:
            if restore_proposal and proposal and proposal.get("segments"):
                editable_segments = proposal["segments"]
            elif review and review.get("segments"):
                editable_segments = review["segments"]
            elif proposal and proposal["status"] == "found" and proposal.get("segments"):
                editable_segments = proposal["segments"]
            else:
                suggested = (detail.get("manual_locator") or {}).get("suggested_window") or {}
                parts = (detail.get("manual_locator") or {}).get("parts") or []
                suggested_source_id = str(suggested.get("source_audio_id") or "")
                if not suggested_source_id:
                    suggested_source_id = next(
                        (
                            str(part["source_audio_id"])
                            for part in parts
                            if isinstance(part, dict) and part.get("source_audio_id")
                        ),
                        "",
                    )
                editable_segments = (
                    [
                        {
                            "source_audio_id": suggested_source_id,
                            "start_sec": None,
                            "end_sec": None,
                        }
                    ]
                    if suggested_source_id
                    else []
                )
        elif restore_proposal:
            editable_segments = proposal["segments"]
        elif review and review.get("segments"):
            editable_segments = review["segments"]
        else:
            editable_segments = proposal["segments"]
        if edited_trim_flags is not None:
            editable_start_trimmed, editable_end_trimmed = edited_trim_flags
        elif restore_proposal:
            editable_start_trimmed = bool(proposal.get("start_trimmed"))
            editable_end_trimmed = bool(proposal.get("end_trimmed"))
        elif review is not None:
            editable_start_trimmed = bool(review.get("start_trimmed"))
            editable_end_trimmed = bool(review.get("end_trimmed"))
        elif proposal is not None:
            editable_start_trimmed = bool(proposal.get("start_trimmed"))
            editable_end_trimmed = bool(proposal.get("end_trimmed"))
        else:
            editable_start_trimmed = False
            editable_end_trimmed = False
        editor_html = _render_boundary_editor(
            detail,
            editable_segments,
            manual_mode=manual_mode,
            start_trimmed=editable_start_trimmed,
            end_trimmed=editable_end_trimmed,
            has_error=bool(error),
            view_target_kind=view_target_kind,
            queue_state=queue_state,
            can_skip=bool(review is None and queue_context.get("alignment_active")),
            manual_url=manual_url,
            normal_editor_url=normal_editor_url,
        )
        label_values = _effective_label_values(detail, edited_labels)
        candidates = (
            list(edited_cast_candidates)
            if edited_cast_candidates is not None
            else list(
                (detail.get("label_options") or {}).get("cast_candidates") or []
            )
        )
        sidebar_html = _render_label_sidebar(
            detail,
            label_values,
            candidates,
            details_open=bool(error),
        )

    unskip_html = ""
    if queue_context.get("skipped"):
        unskip_html = f"""
<div class="panel">
  <h2>Пропущенная цель</h2>
  <p class="muted">Цель исключена из активной очереди и не получила ручную проверку.</p>
  <form method="post" action="/targets/{quote(clip['clip_id'])}/unskip">
    {view_kind_form_input}
    <button type="submit">Вернуть в очередь</button>
  </form>
</div>
"""

    if review:
        review_segment_details = review["segment_details"]
        review_role = review.get("role")
        review_actor = review.get("actor")
        review_credit = review.get("cast_credit")
        if review_role:
            role_text = (
                f"{review_role['display_name']} · "
                f"{review['role_id']}"
            )
        else:
            role_text = review["role_id"] or "не указана"
        if review_actor:
            actor_text = f"{review_actor['display_name']} · {review['actor_id']}"
        else:
            actor_text = review["actor_id"] or "не подтверждён"
        if review_credit:
            credit_text = (
                f"{review_credit.get('provenance') or '—'} · "
                f"исходно: {review_credit.get('raw_item') or ''} · "
                f"{review['cast_credit_id']}"
            )
        else:
            credit_text = review["cast_credit_id"] or "не указан"
        flags_html = " ".join(
            _badge(flag, "info") for flag in review.get("quality_flags") or []
        ) or '<span class="muted">нет</span>'
        review_action = ""
        if (
            proposal
            and proposal.get("segments")
            and (detail["proposal_changed"] or manual_existing)
        ):
            proposal_fields = [
                f'<input type="hidden" name="segment_count" value="{len(proposal["segments"])}">',
                '<input type="hidden" name="segments_source" value="alignment">',
                (
                    '<input type="hidden" name="start_trimmed" value="'
                    + ("1" if proposal.get("start_trimmed") else "0")
                    + '">'
                ),
                (
                    '<input type="hidden" name="end_trimmed" value="'
                    + ("1" if proposal.get("end_trimmed") else "0")
                    + '">'
                ),
            ]
            for index, segment in enumerate(proposal["segments"]):
                proposal_fields.extend(
                    [
                        f'<input type="hidden" name="segment_{index}_source_audio_id" value="{_esc(segment.get("source_audio_id") or "")}">',
                        f'<input type="hidden" name="segment_{index}_start_sec" value="{_esc(_format_edit_value(segment.get("start_sec")))}">',
                        f'<input type="hidden" name="segment_{index}_end_sec" value="{_esc(_format_edit_value(segment.get("end_sec")))}">',
                    ]
                )
            action_label = (
                "Использовать предложенные границы"
                if manual_existing
                else "Принять текущее предложение как проверенное"
            )
            review_action = f"""
<form class="inline-form" method="post" action="/targets/{quote(clip['clip_id'])}/review">
  {view_kind_form_input}
  {''.join(proposal_fields)}
  <button type="submit" class="secondary">{_esc(action_label)}</button>
</form>
"""
        review_html = f"""
<div class="panel">
  <h2>Сохранённая проверка</h2>
  <p><strong>revision {_esc(review['review_revision'])}</strong> · {_esc(review['review_status'])} ·
  segments_source=<span class="mono">{_esc(review.get('segments_source') or 'alignment')}</span> ·
  basis <span class="mono">{_esc(review['basis_proposal_id'])}</span></p>
  {_render_segment_table(review_segment_details)}
  <div class="meta-grid">
    <div><dt>Роль</dt><dd>{_esc(role_text)}</dd></div>
    <div><dt>Актёр</dt><dd>{_esc(actor_text)}</dd></div>
    <div><dt>Кредит каста</dt><dd>{_esc(credit_text)}</dd></div>
    <div><dt>Основание роли</dt><dd>{_esc(review.get('role_evidence') or '—')}</dd></div>
    <div><dt>Сцена</dt><dd class="mono">{_esc(review.get('scene_id') or '—')}</dd></div>
    <div><dt>Флаги обрезки</dt><dd>start_trimmed={str(bool(review.get('start_trimmed'))).lower()} · end_trimmed={str(bool(review.get('end_trimmed'))).lower()}</dd></div>
  </div>
  <p><strong>Флаги качества:</strong> {flags_html}</p>
  <p><strong>Заметки:</strong> {_esc(review.get('notes') or '—')}</p>
  {review_action}
</div>
"""
        basis_html = ""
        if detail["proposal_changed"] and detail.get("basis_proposal"):
            basis = detail["basis_proposal"]
            basis_html = f"""
<div class="panel">
  <h3>Проверенное предложение (основание проверки)</h3>
  <p class="mono">{_esc(basis['proposal_id'])} · status={_esc(basis['status'])}</p>
  {_render_segment_table(basis['segment_details'], raw_segments=basis['raw_segments'])}
</div>
"""
    else:
        review_note = (
            "Цель пропущена. Верните её в очередь, чтобы изменить границы и сохранить проверку."
            if queue_context.get("skipped")
            else (
                "Автоматическое выравнивание не дало интервалов для этой цели. Заполните ручную привязку и метки в блоке выше."
                if manual_mode
                else "Запись ещё не проверена. Исправьте границы и метаданные в блоке выше и нажмите «Сохранить» или «Сохранить и далее»."
            )
        )
        review_html = f"""
<div class="panel">
  <h2>Проверка</h2>
  <p class="muted">{_esc(review_note)}</p>
</div>
"""
        basis_html = ""

    history_html = ""
    if len(detail["proposal_history"]) > 1:
        rows = []
        for item in detail["proposal_history"]:
            rows.append(
                "<tr>"
                f"<td class=\"mono\">{_esc(item['proposal_id'])}</td>"
                f"<td>{_esc(item['status'])}</td>"
                f"<td>{_esc(item['reason'] or '—')}</td>"
                f"<td>{_esc(len(item['segments']))}</td>"
                f"<td class=\"mono\">{_esc(item['created_at'])}</td>"
                "</tr>"
            )
        history_html = f"""
<details class="panel">
  <summary>История предложений ({len(detail['proposal_history'])})</summary>
  <table><thead><tr><th>Proposal</th><th>Status</th><th>Reason</th><th>Сегментов</th><th>Создано</th></tr></thead>
  <tbody>{''.join(rows)}</tbody></table>
</details>
"""

    text_section_html = f"""
<h2>Текст абзаца</h2>
{previous_html}
<div class="paragraph">{_esc(target['text_before'])}<mark>{_esc(target['highlighted_text'])}</mark>{_esc(target['text_after'])}</div>
<p class="muted">Абзац <span class="mono">{_esc(detail['paragraph']['paragraph_id'])}</span>,
смещение <span class="mono">{target['offset_start']}–{target['offset_end']}</span>.
Структурный абзац: <span class="mono">{_esc(detail['paragraph']['paragraph_id'])}</span>.</p>
{next_html}
"""
    if sidebar_html:
        workspace_html = f"""
<div class="review-workspace" id="review-workspace">
  <div class="review-main">
    {text_section_html}
    {proposal_body}
    {editor_html}
  </div>
  {sidebar_html}
</div>
"""
    else:
        workspace_html = text_section_html + proposal_body

    queue_href = "/queue"
    if target_query:
        queue_href += "?" + urlencode(target_query)
    body = f"""
<p><a href="{queue_href}">← К очереди</a></p>
<h1><span class="mono">{_esc(clip['target_id'])}</span></h1>
<div>{''.join(badges)}</div>
{nav_html}
{''.join(warnings)}
<div class="panel">
  <div class="meta-grid">
    <div><dt>clip_id</dt><dd class="mono">{_esc(clip['clip_id'])}</dd></div>
    <div><dt>target_kind</dt><dd>{_esc(clip['target_kind'])}</dd></div>
    <div><dt>Том</dt><dd>Том {_esc(clip['volume_number'])} · {_esc(clip['volume_title'])} <span class="muted mono">· ID: {_esc(clip['volume_id'])}</span></dd></div>
    <div><dt>Раздел</dt><dd>{_esc(section['section_ordinal'])} · {_esc(section['section_id'])} · {_esc(section['title'] or section['section_kind'] or '')}</dd></div>
    <div><dt>Запись</dt><dd>{_esc(clip['recording_id'])} · {_esc(clip['recording_title'])}</dd></div>
    <div><dt>Версия текста</dt><dd class="mono">{_esc(clip['text_revision'])} {'' if clip['text_is_current'] else '(архивная)'}</dd></div>
    <div><dt>Позиция в очереди</dt><dd>{_esc(queue_context['position'] if queue_context['position'] is not None else '—')} / {_esc(queue_context['total'])}</dd></div>
    <div><dt>Проверено / осталось</dt><dd>{_esc(queue_context['reviewed'])} / {_esc(queue_context['unreviewed'])}</dd></div>
    <div><dt>Последний запуск</dt><dd class="mono">{_esc(clip['last_alignment_run_id'])}</dd></div>
  </div>
</div>
{workspace_html}
{unskip_html}
{review_html}
{basis_html}
{history_html}
"""
    return _page(clip["target_id"], body, notice=notice, error=error)


@dataclass
class WebResponse:
    status: int
    body: bytes
    content_type: str
    headers: dict[str, str] = field(default_factory=dict)


class AnnotationApplication:
    """Socket-independent request routing shared by the HTTP server and tests."""

    def __init__(
        self,
        library: AnnotationLibrary,
        *,
        preparation: PreparationPipeline | None = None,
    ) -> None:
        self.library = library
        self.preparation = preparation or PreparationPipeline(library)

    @staticmethod
    def _html(payload: bytes, status: int = 200) -> WebResponse:
        return WebResponse(status=status, body=payload, content_type="text/html; charset=utf-8")

    @staticmethod
    def _json(data: Any, status: int = 200) -> WebResponse:
        payload = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return WebResponse(status=status, body=payload, content_type="application/json; charset=utf-8")

    @staticmethod
    def _redirect(location: str) -> WebResponse:
        return WebResponse(
            status=int(HTTPStatus.SEE_OTHER),
            body=b"",
            content_type="text/plain; charset=utf-8",
            headers={"Location": location},
        )

    @staticmethod
    def _target_path(
        clip_id: str,
        *,
        target_kind: str | None = None,
        queue_state: _QueueViewState | None = None,
        notice: str | None = None,
    ) -> str:
        params: dict[str, str] = {}
        if queue_state is not None:
            params.update(queue_state.query_params())
        elif target_kind:
            params["target_kind"] = target_kind
        if notice:
            params["notice"] = notice
        suffix = f"?{urlencode(params)}" if params else ""
        return f"/targets/{quote(clip_id)}{suffix}"

    @staticmethod
    def _parse_form_values(body: bytes) -> dict[str, list[str]]:
        try:
            decoded = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AnnotationError("form body must be UTF-8") from exc
        return parse_qs(decoded, keep_blank_values=True)

    @staticmethod
    def _parse_form(body: bytes) -> dict[str, str]:
        parsed = AnnotationApplication._parse_form_values(body)
        return {key: values[-1] if values else "" for key, values in parsed.items()}

    @staticmethod
    def _parse_json(body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AnnotationError(f"invalid JSON body: {exc}") from exc
        if not isinstance(data, dict):
            raise AnnotationError("JSON body must be an object")
        return data

    @staticmethod
    def _cleanup_multipart_form(form: MultipartForm) -> None:
        for uploads in form.files.values():
            for upload in uploads:
                try:
                    upload.temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _parse_multipart_body(self, body: bytes, content_type: str) -> MultipartForm:
        return parse_multipart_stream(
            io.BytesIO(body),
            len(body),
            content_type,
            temp_dir=self.library.workspace / ".upload-tmp",
        )

    def _store_uploaded_file(
        self,
        upload: MultipartFile,
        *,
        category: str,
        allowed_suffixes: tuple[str, ...],
    ) -> dict[str, Any]:
        file_name = _safe_upload_filename(upload.filename)
        suffix = Path(file_name).suffix.lower()
        if suffix not in allowed_suffixes:
            raise AnnotationImportError(
                f"file {file_name} has unsupported extension; expected "
                + ", ".join(allowed_suffixes)
            )
        if upload.size_bytes <= 0:
            raise AnnotationImportError(f"uploaded file is empty: {file_name}")
        final_dir = self.library.workspace / "media" / category / upload.content_sha256
        final_dir.mkdir(parents=True, exist_ok=True)
        final_path = final_dir / file_name
        if final_path.exists():
            upload.temp_path.unlink(missing_ok=True)
        else:
            upload.temp_path.replace(final_path)
        return {
            "file_name": file_name,
            "path": str(final_path),
            "content_sha256": upload.content_sha256,
            "size_bytes": upload.size_bytes,
            "content_type": upload.content_type,
        }

    def _save_audio_batch(
        self,
        volume_id: str,
        uploads: list[MultipartFile],
    ) -> dict[str, Any]:
        for upload in uploads:
            if Path(_safe_upload_filename(upload.filename)).suffix.lower() != ".mp3":
                raise AnnotationImportError(
                    f"file {upload.filename} is not an MP3; select .mp3 parts"
                )
        stored_files = [
            self._store_uploaded_file(
                upload,
                category="audio",
                allowed_suffixes=(".mp3",),
            )
            for upload in uploads
        ]
        ordered_identity = sorted(
            (item["content_sha256"], item["file_name"]) for item in stored_files
        )
        batch_id = "batch-" + sha256_text(
            canonical_json([volume_id, ordered_identity])
        )[:16]
        batch_payload = {
            "schema_version": 1,
            "batch_id": batch_id,
            "volume_id": volume_id,
            "created_at": utc_now(),
            "files": stored_files,
        }
        batch_path = (
            self.library.workspace
            / "uploads"
            / "audio"
            / "batches"
            / f"{batch_id}.json"
        )
        write_json(batch_payload, str(batch_path))
        return batch_payload

    def _dispatch_multipart(self, path: str, form: MultipartForm) -> WebResponse:
        try:
            if path == "/prepare/text":
                fields = {
                    key: values[-1] if values else ""
                    for key, values in form.fields.items()
                }
                try:
                    uploaded = form.files.get("fb2_file", [])
                    if len(uploaded) != 1:
                        raise AnnotationImportError(
                            "выберите один файл FB2 или ZIP"
                        )
                    stored = self._store_uploaded_file(
                        uploaded[0],
                        category="fb2",
                        allowed_suffixes=(".fb2", ".zip"),
                    )
                    try:
                        volume_number = int(fields.get("volume_number") or "1")
                    except ValueError as exc:
                        raise AnnotationError("volume_number must be an integer") from exc
                    result = self.library.import_volume_text(
                        volume_id=str(fields.get("volume_id") or ""),
                        volume_number=volume_number,
                        volume_title=fields.get("volume_title") or None,
                        source_path=stored["path"],
                        member=fields.get("member") or None,
                    )
                except (AnnotationError, OSError, ValueError) as exc:
                    return self._html(
                        _render_preparation(
                            self.library,
                            {},
                            values=fields,
                            error=str(exc),
                        ),
                        status=400,
                    )
                notice = (
                    f"Том {result['volume_id']} разобран: разделов {len(result['sections'])}, "
                    f"абзацев {result['paragraphs']}, целей {result['targets']}."
                )
                return self._redirect(
                    f"/prepare?{urlencode({'volume_id': result['volume_id'], 'notice': notice})}"
                )

            if path == "/prepare/audio":
                fields = {
                    key: values[-1] if values else ""
                    for key, values in form.fields.items()
                }
                volume_id = str(fields.get("volume_id") or "").strip()
                try:
                    if not volume_id:
                        raise AnnotationError("выберите том для записи")
                    volumes = self.library.summary()["volumes"]
                    if not any(item["volume_id"] == volume_id for item in volumes):
                        raise AnnotationError(f"том не найден: {volume_id}")
                    uploads = [
                        item
                        for item in form.files.get("audio_files", [])
                        if item.filename.strip()
                    ]
                    if not uploads:
                        raise AnnotationImportError("выберите один или несколько MP3")
                    batch = self._save_audio_batch(volume_id, uploads)
                except (AnnotationError, OSError, ValueError) as exc:
                    return self._html(
                        _render_preparation(
                            self.library,
                            {"volume_id": volume_id} if volume_id else {},
                            values=fields,
                            error=str(exc),
                        ),
                        status=400,
                    )
                notice = (
                    f"Загружено MP3: {len(batch['files'])}. "
                    "Проверьте предложенные группы, порядок и разделы."
                )
                return self._redirect(
                    "/prepare?"
                    + urlencode(
                        {
                            "volume_id": volume_id,
                            "batch": batch["batch_id"],
                            "notice": notice,
                        }
                    )
                )
            raise AnnotationNotFoundError(f"route not found: {path}")
        finally:
            self._cleanup_multipart_form(form)

    def _prepare_settings_from_form(self, form: dict[str, str]) -> dict[str, Any]:
        def parse_float(key: str, default: float) -> float:
            raw_value = form.get(key)
            if raw_value is None or str(raw_value).strip() == "":
                return default
            try:
                return float(raw_value)
            except ValueError as exc:
                raise AnnotationError(f"{key} must be a number") from exc

        return {
            "model_selector": form.get("model_selector") or "base",
            "model_revision": form.get("model_revision") or "main",
            "allow_download": str(form.get("allow_download") or "").strip().lower()
            in ("1", "true", "yes", "on"),
            "cpu_threads": int(form.get("cpu_threads") or 4),
            "window_seconds": parse_float("window_seconds", 30.0),
            "overlap_seconds": parse_float("overlap_seconds", 5.0),
            "cache_dir": form.get("cache_dir") or str(self.library.workspace / "asr" / "cache"),
            "model_cache_dir": form.get("model_cache_dir")
            or str(self.library.workspace / "asr" / "models"),
            "model_dir": form.get("model_dir") or None,
        }

    def _handle_prepare_confirm(
        self,
        form_values: dict[str, list[str]],
        form: dict[str, str],
    ) -> WebResponse:
        batch_id = str(form.get("batch_id") or "").strip()
        volume_id = str(form.get("volume_id") or "").strip()
        render_values = dict(form)
        render_values["section_ids"] = [
            value.strip() for value in form_values.get("section_ids", []) if value.strip()
        ]
        try:
            batch = _load_audio_batch(self.library, batch_id)
            batch_volume_id = str(batch.get("volume_id") or "")
            if volume_id and batch_volume_id and volume_id != batch_volume_id:
                raise AnnotationError("набор MP3 относится к другому тому")
            volume_id = batch_volume_id or volume_id
            groups = suggest_audio_groups(
                [str(item["path"]) for item in batch["files"]]
            )["groups"]
            try:
                selected_group_index = int(form.get("selected_group") or "0")
            except ValueError as exc:
                raise AnnotationError("selected_group must be an integer") from exc
            if not 0 <= selected_group_index < len(groups):
                raise AnnotationError("выберите предложенную группу MP3")
            render_values["selected_group"] = str(selected_group_index)
            selected_group = groups[selected_group_index]
            group_parts = list(selected_group["parts"])
            positions: list[tuple[int, dict[str, Any]]] = []
            for part_index, part in enumerate(group_parts):
                raw_position = form.get(
                    f"order_{selected_group_index}_{part_index}",
                    str(part_index + 1),
                )
                try:
                    position = int(raw_position)
                except ValueError as exc:
                    raise AnnotationError("порядок частей должен быть целым числом") from exc
                positions.append((position, part))
            expected = set(range(1, len(group_parts) + 1))
            if {position for position, _ in positions} != expected:
                raise AnnotationError(
                    "порядок частей должен содержать уникальные номера от 1 до "
                    f"{len(group_parts)}"
                )
            positions.sort(key=lambda item: item[0])
            ordered_paths = [part["path"] for _, part in positions]
            section_ids = render_values["section_ids"]
            if not section_ids:
                raise AnnotationError("отметьте хотя бы один раздел записи")
            recording_id = str(form.get("recording_id") or "").strip()
            if not recording_id:
                raise AnnotationError("recording_id обязателен")
            recording_title = str(form.get("recording_title") or "").strip() or None
            settings = self._prepare_settings_from_form(form)
            prepared = self.preparation.prepare_run(
                volume_id=volume_id,
                recording_id=recording_id,
                recording_title=recording_title,
                section_ids=section_ids,
                audio_parts=ordered_paths,
                settings=settings,
            )
            reused_existing = prepared["status"] in ("running", "completed")
            run = prepared if reused_existing else self.preparation.start(prepared["run_id"])
        except (AnnotationError, OSError, ValueError) as exc:
            return self._html(
                _render_preparation(
                    self.library,
                    {"volume_id": volume_id, "batch": batch_id},
                    values=render_values,
                    error=str(exc),
                ),
                status=400,
            )
        notice = (
            "Запуск уже выполнен; открыт сохранённый результат."
            if reused_existing and run["status"] == "completed"
            else (
                "Запуск уже выполняется."
                if reused_existing and run["status"] == "running"
                else (
                    "Запуск завершён."
                    if run["status"] == "completed"
                    else ("Запуск подготовлен." if run["status"] == "prepared" else "Запуск начат.")
                )
            )
        )
        return self._redirect(
            f"/prepare/runs/{quote(run['run_id'])}?{urlencode({'notice': notice})}"
        )

    @staticmethod
    def _encode_playback_segments(segments: list[dict[str, Any]]) -> str:
        payload = json.dumps(
            segments,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")

    @staticmethod
    def _decode_playback_segments(token: str | None) -> list[dict[str, Any]] | None:
        if not token:
            return None
        if len(token) > 65536:
            raise AnnotationError("playback segment token is too large")
        try:
            padded = token + "=" * (-len(token) % 4)
            raw = base64.urlsafe_b64decode(padded.encode("ascii"))
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeError, ValueError, binascii.Error, json.JSONDecodeError) as exc:
            raise AnnotationError("invalid playback segment token") from exc
        if not isinstance(data, list):
            raise AnnotationError("playback segment token must decode to a list")
        return data

    @staticmethod
    def _segments_from_form(form: dict[str, str]) -> list[dict[str, Any]] | None:
        if "segment_count" not in form:
            return None
        raw_count = form.get("segment_count", "")
        try:
            count = int(raw_count)
        except (TypeError, ValueError) as exc:
            raise AnnotationError("segment_count must be an integer") from exc
        if count < 0 or count > 100:
            raise AnnotationError("segment_count is out of range")

        def parse_value(raw: str | None) -> Any:
            if raw is None:
                return None
            try:
                return float(raw)
            except ValueError:
                return raw

        segments: list[dict[str, Any]] = []
        for index in range(count):
            segments.append(
                {
                    "source_audio_id": form.get(
                        f"segment_{index}_source_audio_id", ""
                    ),
                    "start_sec": parse_value(
                        form.get(f"segment_{index}_start_sec")
                    ),
                    "end_sec": parse_value(form.get(f"segment_{index}_end_sec")),
                }
            )
        return segments

    def _playback_plan_payload(
        self,
        clip_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        mode = payload.get("mode") or "clip"
        if not isinstance(mode, str):
            raise AnnotationError("playback mode must be a string")
        context_sec = payload.get("context_sec", DEFAULT_CONTEXT_SECONDS)
        if context_sec is None or context_sec == "":
            context_sec = DEFAULT_CONTEXT_SECONDS
        segments = payload.get("segments")
        plan = self.library.build_playback_plan(
            clip_id,
            segments=segments,
            mode=mode,
            context_sec=context_sec,
        )
        params: dict[str, str] = {"mode": plan["mode"]}
        if plan["mode"] == "context":
            params["context_sec"] = f"{float(plan['context_sec']):.6f}"
        params["segments"] = self._encode_playback_segments(plan["source_segments"])
        plan["audio_url"] = (
            f"/api/targets/{quote(clip_id)}/playback.wav?{urlencode(params)}"
        )
        return plan

    def _playback_wav_response(
        self,
        clip_id: str,
        query: dict[str, str],
    ) -> WebResponse:
        mode = query.get("mode") or "clip"
        context_raw = query.get("context_sec")
        if context_raw is None or context_raw == "":
            context_sec: Any = DEFAULT_CONTEXT_SECONDS
        else:
            try:
                context_sec = float(context_raw)
            except ValueError as exc:
                raise AnnotationError("context_sec must be a number") from exc
        segments = self._decode_playback_segments(query.get("segments"))
        plan = self.library.build_playback_plan(
            clip_id,
            segments=segments,
            mode=mode,
            context_sec=context_sec,
        )
        wav_bytes = render_playback_wav(plan)
        return WebResponse(
            status=200,
            body=wav_bytes,
            content_type="audio/wav",
            headers={
                "Content-Disposition": f'inline; filename="{clip_id}.wav"',
                "Accept-Ranges": "bytes",
            },
        )

    @staticmethod
    def _apply_audio_range(
        response: WebResponse,
        range_header: str | None,
    ) -> WebResponse:
        if not response.content_type.startswith("audio/"):
            return response
        if "Accept-Ranges" not in response.headers:
            response.headers["Accept-Ranges"] = "bytes"
        if not range_header or response.status != 200:
            return response

        total = len(response.body)
        header = range_header.strip()

        def unsatisfied() -> WebResponse:
            return WebResponse(
                status=int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE),
                body=b"",
                content_type="text/plain; charset=utf-8",
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes */{total}",
                },
            )

        if total <= 0 or not header.lower().startswith("bytes=") or "," in header:
            return unsatisfied()
        spec = header[6:].strip()
        try:
            start_raw, end_raw = spec.split("-", 1)
            if start_raw == "":
                suffix = int(end_raw)
                if suffix <= 0:
                    return unsatisfied()
                start = max(0, total - suffix)
                end = total - 1
            else:
                start = int(start_raw)
                end = int(end_raw) if end_raw else total - 1
                if start < 0 or start >= total or end < start:
                    return unsatisfied()
                end = min(end, total - 1)
        except ValueError:
            return unsatisfied()

        headers = dict(response.headers)
        headers["Accept-Ranges"] = "bytes"
        headers["Content-Range"] = f"bytes {start}-{end}/{total}"
        return WebResponse(
            status=int(HTTPStatus.PARTIAL_CONTENT),
            body=response.body[start : end + 1],
            content_type=response.content_type,
            headers=headers,
        )

    def _import_from_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        volume_number_raw = payload.get("volume_number", 1)
        if isinstance(volume_number_raw, bool):
            raise AnnotationError("volume_number must be an integer")
        try:
            volume_number = int(volume_number_raw)
        except (TypeError, ValueError) as exc:
            raise AnnotationError("volume_number must be an integer") from exc
        alignment_value = payload.get("alignment_jsonl", payload.get("alignments"))
        alignment_paths = _split_lines(alignment_value)
        if not alignment_paths:
            raise AnnotationImportError("at least one alignment JSONL path is required")
        fb2_jsonl = payload.get("fb2_jsonl") or payload.get("text_jsonl")
        if not isinstance(fb2_jsonl, str) or not fb2_jsonl.strip():
            raise AnnotationImportError("fb2_jsonl is required")
        return self.library.import_alignment(
            volume_id=str(payload.get("volume_id") or ""),
            volume_number=volume_number,
            volume_title=payload.get("volume_title") or None,
            text_jsonl=fb2_jsonl.strip(),
            recording_id=str(payload.get("recording_id") or ""),
            recording_title=payload.get("recording_title") or None,
            alignment_jsonl=alignment_paths,
            alignment_metadata=_split_lines(payload.get("alignment_metadata")) or None,
            recording_sections=_split_sections(payload.get("recording_sections")),
            audio_parts=_split_lines(payload.get("audio_parts")),
            audio_search_dirs=_split_lines(payload.get("audio_search_dirs")),
        )

    def _error_response(self, exc: Exception, *, json_response: bool) -> WebResponse:
        if isinstance(exc, AnnotationNotFoundError):
            status = int(HTTPStatus.NOT_FOUND)
        elif isinstance(exc, (AnnotationError, AnnotationImportError, ValueError)):
            status = int(HTTPStatus.BAD_REQUEST)
        else:
            status = int(HTTPStatus.INTERNAL_SERVER_ERROR)
            print(f"[annotation-app] unexpected error: {exc!r}", file=sys.stderr, flush=True)
        if json_response:
            return self._json({"error": str(exc)}, status=status)
        return self._html(
            _page("Ошибка", f'<div class="error">{_esc(exc)}</div>'), status=status
        )

    def _dispatch_get(self, path: str, query: dict[str, str]) -> WebResponse:
        if path == "/api/health":
            return self._json({"status": "ok", "schema_version": 1})
        if path == "/":
            return self._redirect("/review")
        if path == "/review":
            state, _filter_error = _parse_queue_state(query, strict=True)
            resume = self.library.review_resume(
                target_kind=state.target_kind,
                queue_filters=state.filters,
            )
            if resume["clip_id"]:
                location = f"/targets/{quote(resume['clip_id'])}"
                redirect_params = state.query_params()
                if resume["all_reviewed"]:
                    redirect_params["notice"] = (
                        "Все активные цели проверены. Открыта первая "
                        "сохранённая цель."
                    )
                if redirect_params:
                    location += "?" + urlencode(redirect_params)
                return self._redirect(location)
            if state.target_kind or state.filters.active_count:
                note = (
                    'По выбранным фильтрам нет активных целей. '
                    '<a href="/queue">Измените условия в очереди</a>.'
                )
            else:
                note = (
                    'В активной очереди пока нет целей. '
                    'Импортируйте выравнивание на экране <a href="/import">Импорт</a>.'
                )
            body = f'<h1>Разметка</h1><div class="panel muted">{note}</div>'
            return self._html(_page("Разметка", body))
        if path == "/library":
            return self._html(_render_library(self.library, notice=query.get("notice")))
        if path == "/import":
            return self._html(_render_import_form())
        if path == "/prepare":
            return self._html(
                _render_preparation(
                    self.library,
                    query,
                    notice=query.get("notice"),
                )
            )
        if path.startswith("/prepare/runs/"):
            run_id = path.removeprefix("/prepare/runs/")
            run = self.library.get_preparation_run(run_id)
            return self._html(
                _render_preparation_run(
                    self.library,
                    run,
                    notice=query.get("notice"),
                )
            )
        if path == "/queue":
            return self._html(_render_queue(self.library, query))
        if path == "/cast":
            return self._html(
                _render_cast(
                    self.library,
                    query,
                    notice=query.get("notice"),
                )
            )
        if path == "/api/library/summary":
            return self._json(self.library.summary())
        if path == "/api/preparation/sections":
            items = self.library.list_sections(
                volume_id=query.get("volume_id") or None
            )
            return self._json({"items": items, "total": len(items)})
        if path == "/api/preparation/runs":
            limit_raw = query.get("limit")
            limit = int(limit_raw) if limit_raw not in (None, "") else 50
            items = self.library.list_preparation_runs(
                volume_id=query.get("volume_id") or None,
                recording_id=query.get("recording_id") or None,
                limit=limit,
            )
            return self._json({"items": items, "total": len(items)})
        if path.startswith("/api/preparation/runs/"):
            run_id = path.removeprefix("/api/preparation/runs/")
            return self._json(self.library.get_preparation_run(run_id))
        if path == "/api/cast/summary":
            return self._json(self.library.cast_summary())
        if path in ("/api/cast/candidates", "/api/cast/credits"):
            role_id = query.get("role_id") or None
            role_name = query.get("role_name") or None
            role_key = query.get("role_key") or None
            limit_raw = query.get("limit")
            limit = int(limit_raw) if limit_raw not in (None, "") else 200
            if role_id or role_name or role_key:
                items = self.library.cast_candidates(
                    role_id=role_id,
                    role_name=role_name,
                    role_key=role_key,
                    limit=limit,
                )
                return self._json({"items": items, "total": len(items)})
            if path == "/api/cast/candidates":
                return self._json({"items": [], "total": 0})
            items = self.library.search_cast_credits(
                query=query.get("q", ""),
                actor_id=query.get("actor_id") or None,
                limit=limit,
            )
            return self._json({"items": items, "total": len(items)})
        if path == "/api/actors":
            limit_raw = query.get("limit")
            limit = int(limit_raw) if limit_raw not in (None, "") else None
            items = self.library.list_actors(
                query=query.get("q", ""),
                limit=limit,
            )
            return self._json({"items": items, "total": len(items)})
        if path == "/api/role-pins":
            pinned_roles = self.library.list_pinned_role_keys()
            return self._json(
                {"pinned_roles": pinned_roles, "total": len(pinned_roles)}
            )
        if path in ("/api/roles", "/api/roles/options"):
            if path == "/api/roles/options":
                items = self.library.role_picker_options(
                    volume_id=query.get("volume_id") or None,
                    section_id=query.get("section_id") or None,
                    scene_id=query.get("scene_id") or None,
                    query=query.get("q", ""),
                )
            else:
                limit_raw = query.get("limit")
                limit = int(limit_raw) if limit_raw not in (None, "") else None
                items = self.library.list_roles(
                    query=query.get("q", ""),
                    volume_id=query.get("volume_id") or None,
                    section_id=query.get("section_id") or None,
                    scene_id=query.get("scene_id") or None,
                    limit=limit,
                )
            return self._json({"items": items, "total": len(items)})
        if path in ("/api/library/queue", "/api/queue"):
            state, _filter_error = _parse_queue_state(query, strict=True)
            limit_raw = query.get("limit")
            offset_raw = query.get("offset")
            try:
                limit = int(limit_raw) if limit_raw is not None else 50
                offset = int(offset_raw) if offset_raw is not None else 0
            except ValueError as exc:
                raise AnnotationError("limit and offset must be integers") from exc
            return self._json(
                self.library.list_queue(
                    scope=state.scope,
                    target_kind=state.target_kind,
                    filters=state.filters,
                    limit=limit,
                    offset=offset,
                )
            )
        if path == "/api/resolve":
            volume_id = query.get("volume_id") or ""
            target_id = query.get("target_id") or ""
            if not volume_id or not target_id:
                raise AnnotationError("volume_id and target_id are required")
            return self._json(
                self.library.resolve_target(
                    volume_id=volume_id,
                    target_id=target_id,
                    target_kind=query.get("target_kind") or None,
                    recording_id=query.get("recording_id") or None,
                    current_text_only=query.get("current_text_only") in ("1", "true", "yes"),
                )
            )
        if path == "/resolve":
            volume_id = query.get("volume_id") or ""
            target_id = query.get("target_id") or ""
            if not volume_id or not target_id:
                raise AnnotationError("volume_id and target_id are required")
            result = self.library.resolve_target(
                volume_id=volume_id,
                target_id=target_id,
                target_kind=query.get("target_kind") or None,
                recording_id=query.get("recording_id") or None,
                current_text_only=query.get("current_text_only") in ("1", "true", "yes"),
            )
            if result["count"] == 1:
                return self._redirect(f"/targets/{quote(result['clip_id'])}")
            matches_html = "".join(
                f'<li><a class="mono" href="/targets/{quote(match["clip_id"])}">{_esc(match["clip_id"])}</a> '
                f'— {_esc(match["volume_id"])} / {_esc(match["recording_id"])} / {_esc(match["text_revision"])}</li>'
                for match in result["matches"]
            )
            body = "<h1>Найденные цели</h1>"
            if matches_html:
                body += f"<ul>{matches_html}</ul>"
            else:
                body += '<div class="panel muted">Совпадений не найдено.</div>'
            return self._html(
                _page("Поиск цели", body), status=200 if matches_html else 404
            )
        if path.startswith("/api/targets/") and path.endswith("/playback.wav"):
            clip_id = path.removeprefix("/api/targets/").removesuffix("/playback.wav")
            return self._playback_wav_response(clip_id, query)
        if path.startswith("/api/targets/"):
            state, _filter_error = _parse_queue_state(query, strict=True)
            return self._json(
                self.library.get_clip(
                    path.removeprefix("/api/targets/"),
                    target_kind=state.target_kind,
                    queue_filters=state.filters,
                )
            )
        if path.startswith("/targets/"):
            queue_state, filter_error = _parse_queue_state(query)
            if filter_error:
                raise AnnotationError(filter_error)
            detail = self.library.get_clip(
                path.removeprefix("/targets/"),
                target_kind=queue_state.target_kind,
                queue_filters=queue_state.filters,
            )
            restore_proposal = query.get("restore") == "proposal"
            force_manual = str(query.get("manual") or "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            notice = query.get("notice")
            if restore_proposal and not notice:
                notice = "В редакторе восстановлены границы текущего предложения."
            return self._html(
                _render_target(
                    detail,
                    notice=notice,
                    restore_proposal=restore_proposal,
                    view_target_kind=queue_state.target_kind,
                    queue_state=queue_state,
                    force_manual=force_manual,
                )
            )
        raise AnnotationNotFoundError(f"route not found: {path}")

    def _dispatch_post(
        self,
        path: str,
        body: bytes,
        headers: dict[str, str],
    ) -> WebResponse:
        if path == "/prepare/confirm":
            form_values = self._parse_form_values(body)
            form = {
                key: values[-1] if values else ""
                for key, values in form_values.items()
            }
            return self._handle_prepare_confirm(form_values, form)
        if path.startswith("/prepare/runs/"):
            remainder = path.removeprefix("/prepare/runs/")
            run_id, separator, action = remainder.partition("/")
            if separator and action in ("retry", "start"):
                run = self.preparation.retry(run_id)
                notice = "Запуск завершён." if run["status"] == "completed" else "Запуск возобновлён."
                return self._redirect(
                    f"/prepare/runs/{quote(run_id)}?{urlencode({'notice': notice})}"
                )
            if separator and action == "rerun-alignment":
                run = self.preparation.rerun_alignment(run_id)
                notice = (
                    "Выравнивание завершено."
                    if run["status"] == "completed"
                    else "Выравнивание запущено."
                )
                return self._redirect(
                    f"/prepare/runs/{quote(run_id)}?{urlencode({'notice': notice})}"
                )
            raise AnnotationNotFoundError(f"route not found: {path}")
        if path == "/api/preparation/import-volume":
            payload = self._parse_json(body)
            return self._json(
                self.library.import_volume_text(
                    volume_id=str(payload.get("volume_id") or ""),
                    volume_number=payload.get("volume_number", 1),
                    volume_title=payload.get("volume_title") or None,
                    source_path=str(payload.get("source_path") or payload.get("path") or ""),
                    member=payload.get("member") or None,
                    collection_id=str(payload.get("collection_id") or "pargoronskie_bajki"),
                )
            )
        if path == "/api/preparation/suggest":
            payload = self._parse_json(body)
            raw_paths = payload.get("audio_paths", payload.get("paths"))
            if isinstance(raw_paths, str):
                raw_paths = _split_lines(raw_paths)
            if not isinstance(raw_paths, list):
                raise AnnotationError("audio_paths must be a list")
            return self._json(suggest_audio_groups(raw_paths))
        if path == "/api/preparation/prepare":
            payload = self._parse_json(body)
            section_ids = payload.get("section_ids")
            if isinstance(section_ids, str):
                section_ids = _split_sections(section_ids) or []
            if not isinstance(section_ids, list):
                raise AnnotationError("section_ids must be a list")
            audio_parts = payload.get("audio_parts") or payload.get("parts")
            if isinstance(audio_parts, str):
                audio_parts = _split_lines(audio_parts)
            if not isinstance(audio_parts, list):
                raise AnnotationError("audio_parts must be a list")
            prepared = self.preparation.prepare_run(
                volume_id=str(payload.get("volume_id") or ""),
                recording_id=str(payload.get("recording_id") or ""),
                recording_title=payload.get("recording_title") or None,
                section_ids=[str(item) for item in section_ids],
                audio_parts=audio_parts,
                settings=payload.get("settings") or payload.get("run_settings"),
                part_ranges=payload.get("part_ranges"),
            )
            if payload.get("start", True):
                if prepared["status"] not in ("running", "completed"):
                    prepared = self.preparation.start(prepared["run_id"])
            return self._json(prepared)
        if path.startswith("/api/preparation/runs/"):
            remainder = path.removeprefix("/api/preparation/runs/")
            run_id, separator, action = remainder.partition("/")
            if separator and action in ("retry", "start"):
                return self._json(self.preparation.retry(run_id))
            if separator and action == "rerun-alignment":
                return self._json(self.preparation.rerun_alignment(run_id))
            raise AnnotationNotFoundError(f"route not found: {path}")
        if path == "/import":
            form = self._parse_form(body)
            try:
                result = self._import_from_payload(form)
            except Exception as exc:
                status = 400 if isinstance(exc, (AnnotationError, ValueError)) else 500
                return self._html(_render_import_form(form, error=str(exc)), status=status)
            notice = (
                f"Импортировано строк: {result['rows']} · found: {result['found']} · "
                f"not found: {result['not_found']} · новых клипов: {result['clips_created']} · "
                f"новых предложений: {result['proposals_created']} · "
                f"изменённых проверенных предложений: {result['changed_reviewed_proposals']}"
            )
            return self._redirect(f"/library?{urlencode({'notice': notice})}")
        if path == "/api/import":
            payload = self._parse_json(body)
            return self._json(self._import_from_payload(payload))
        if path == "/cast/import":
            form = self._parse_form(body)
            csv_path = str(form.get("csv_path") or "").strip()
            try:
                if not csv_path:
                    raise AnnotationError("csv_path is required")
                result = self.library.import_cast_credits(csv_path)
            except AnnotationError as exc:
                return self._html(
                    _render_cast(
                        self.library,
                        {},
                        error=str(exc),
                        csv_path=csv_path,
                    ),
                    status=400,
                )
            notice = (
                f"Импортировано строк каста: {result['rows']} · новых актёров: "
                f"{result['actors_created']} · новых кредитов: {result['credits_created']} · "
                f"повторный снимок: {'да' if result['reimported'] else 'нет'}"
            )
            return self._redirect(f"/cast?{urlencode({'notice': notice})}")
        if path == "/api/cast/import":
            payload = self._parse_json(body)
            csv_path = str(payload.get("csv_path") or payload.get("path") or "").strip()
            if not csv_path:
                raise AnnotationError("csv_path is required")
            return self._json(self.library.import_cast_credits(csv_path))
        if path in ("/api/role-pins", "/api/roles/pins"):
            payload = self._parse_json(body)
            role_key = str(
                payload.get("role_key")
                or payload.get("normalized_key")
                or payload.get("role_name")
                or ""
            ).strip()
            if not role_key:
                raise AnnotationError("role_key is required")
            pinned_roles = self.library.set_role_pin(
                role_key,
                payload.get("pinned", True),
            )
            return self._json({"pinned_roles": pinned_roles, "total": len(pinned_roles)})
        if path == "/api/roles":
            payload = self._parse_json(body)
            return self._json(
                self.library.create_role(
                    payload.get("name") or payload.get("display_name"),
                )
            )
        if path.startswith("/api/targets/") and path.endswith("/playback-plan"):
            clip_id = path.removeprefix("/api/targets/").removesuffix("/playback-plan")
            payload = self._parse_json(body)
            return self._json(self._playback_plan_payload(clip_id, payload))
        if path.startswith("/api/targets/") and path.endswith("/skip"):
            clip_id = path.removeprefix("/api/targets/").removesuffix("/skip")
            return self._json(self.library.skip_clip(clip_id))
        if path.startswith("/api/targets/") and path.endswith("/unskip"):
            clip_id = path.removeprefix("/api/targets/").removesuffix("/unskip")
            return self._json(self.library.unskip_clip(clip_id))
        if path.startswith("/api/reviews/"):
            clip_id = path.removeprefix("/api/reviews/")
            payload = self._parse_json(body)
            return self._json(
                self.library.save_review(
                    clip_id,
                    segments=payload.get("segments"),
                    segments_source=payload.get("segments_source"),
                    start_trimmed=payload.get("start_trimmed"),
                    end_trimmed=payload.get("end_trimmed"),
                    role_id=payload.get("role_id"),
                    actor_id=payload.get("actor_id"),
                    role_evidence=payload.get("role_evidence"),
                    cast_credit_id=payload.get("cast_credit_id"),
                    scene_id=payload.get("scene_id"),
                    quality_flags=payload.get("quality_flags"),
                    notes=payload.get("notes"),
                    review_status=str(payload.get("review_status") or "reviewed"),
                    file=payload.get("file"),
                )
            )
        if path.startswith("/targets/") and path.endswith("/skip"):
            clip_id = path.removeprefix("/targets/").removesuffix("/skip")
            form = self._parse_form(body)
            queue_state = _queue_state_from_form(form)
            self.library.skip_clip(clip_id)
            next_clip_id = None
            if form.get("after", "next") != "stay":
                next_clip_id = self.library.next_unreviewed_clip_id(
                    clip_id,
                    target_kind=queue_state.target_kind,
                    queue_filters=queue_state.filters,
                )
            if next_clip_id and next_clip_id != clip_id:
                return self._redirect(
                    self._target_path(next_clip_id, queue_state=queue_state)
                )
            queue_params = {"scope": "active"}
            queue_params.update(queue_state.query_params())
            queue_params["notice"] = (
                "Цель пропущена. Дальше нет непроверенных целей по выбранным фильтрам."
                if queue_state.target_kind or queue_state.filters.active_count
                else "Цель пропущена."
            )
            return self._redirect(f"/queue?{urlencode(queue_params)}")
        if path.startswith("/targets/") and path.endswith("/unskip"):
            clip_id = path.removeprefix("/targets/").removesuffix("/unskip")
            form = self._parse_form(body)
            queue_state = _queue_state_from_form(form)
            self.library.unskip_clip(clip_id)
            return self._redirect(
                self._target_path(
                    clip_id,
                    queue_state=queue_state,
                    notice="Цель возвращена в очередь.",
                )
            )
        if path.startswith("/targets/") and path.endswith("/review"):
            clip_id = path.removeprefix("/targets/").removesuffix("/review")
            form_values = self._parse_form_values(body)
            form = {
                key: values[-1] if values else ""
                for key, values in form_values.items()
            }
            segments: list[dict[str, Any]] | None = None
            segments_source = form.get("segments_source") or None
            start_trimmed: bool | None = None
            end_trimmed: bool | None = None
            queue_state = _queue_state_from_form(form)
            try:
                segments = self._segments_from_form(form)
                start_trimmed = _form_bool(form, "start_trimmed")
                end_trimmed = _form_bool(form, "end_trimmed")
                scene_id = form.get("scene_id") if "scene_id" in form else None
                role_id: str | None = None
                if "role_id" in form:
                    raw_role_choice = str(form.get("role_id") or "").strip()
                    if raw_role_choice.startswith("cast:"):
                        role_key = raw_role_choice.removeprefix("cast:")
                        matched_label = next(
                            (
                                item
                                for item in self.library.list_cast_role_labels(
                                    query=role_key
                                )
                                if item["normalized_key"] == role_key
                            ),
                            None,
                        )
                        display_name = (
                            matched_label["name"] if matched_label else role_key
                        )
                        created_role = self.library.create_role(display_name)
                        role_id = created_role["role_id"]
                    elif raw_role_choice.startswith("role:"):
                        role_id = raw_role_choice.removeprefix("role:")
                    else:
                        role_id = raw_role_choice
                actor_id = form.get("actor_id") if "actor_id" in form else None
                role_evidence = (
                    form.get("role_evidence")
                    if "role_evidence" in form
                    else None
                )
                cast_credit_id = (
                    form.get("cast_credit_id")
                    if "cast_credit_id" in form
                    else None
                )
                quality_flags: list[str] | None = None
                if (
                    "quality_flags_present" in form
                    or "quality_flags" in form_values
                    or "custom_quality_flags" in form
                ):
                    quality_flags = []
                    for raw_flag in form_values.get("quality_flags", []):
                        flag = raw_flag.strip()
                        if flag and flag not in quality_flags:
                            quality_flags.append(flag)
                    for raw_flag in re.split(
                        r"[,;\n]+", str(form.get("custom_quality_flags") or "")
                    ):
                        flag = raw_flag.strip()
                        if flag and flag not in quality_flags:
                            quality_flags.append(flag)
                notes = form.get("notes") if "notes" in form else None
                self.library.save_review(
                    clip_id,
                    segments=segments,
                    segments_source=segments_source,
                    start_trimmed=start_trimmed,
                    end_trimmed=end_trimmed,
                    role_id=role_id,
                    actor_id=actor_id,
                    role_evidence=role_evidence,
                    cast_credit_id=cast_credit_id,
                    scene_id=scene_id,
                    quality_flags=quality_flags,
                    notes=notes,
                )
            except AnnotationError as exc:
                if isinstance(exc, AnnotationNotFoundError):
                    raise
                detail = self.library.get_clip(clip_id)
                edited_trim_flags = (
                    (bool(start_trimmed), bool(end_trimmed))
                    if start_trimmed is not None and end_trimmed is not None
                    else None
                )
                edited_labels = {
                    "role_choice": form.get("role_id", ""),
                    "actor_id": form.get("actor_id", ""),
                    "role_evidence": form.get("role_evidence", ""),
                    "cast_credit_id": form.get("cast_credit_id", ""),
                    "scene_id": form.get("scene_id", ""),
                    "quality_flags": [
                        raw.strip()
                        for raw in form_values.get("quality_flags", [])
                        if raw.strip()
                    ],
                    "custom_quality_flags": form.get("custom_quality_flags", ""),
                    "notes": form.get("notes", ""),
                }
                edited_cast_candidates: list[dict[str, Any]] = []
                try:
                    if edited_labels["role_choice"].startswith("cast:"):
                        edited_cast_candidates = self.library.cast_candidates(
                            role_key=edited_labels["role_choice"].removeprefix("cast:"),
                            limit=None,
                        )
                    elif edited_labels["role_choice"]:
                        role_id_value = edited_labels["role_choice"].removeprefix("role:")
                        edited_cast_candidates = self.library.cast_candidates(
                            role_id=role_id_value,
                            limit=None,
                        )
                except AnnotationError:
                    edited_cast_candidates = []
                return self._html(
                    _render_target(
                        detail,
                        error=str(exc),
                        edited_segments=segments,
                        edited_trim_flags=edited_trim_flags,
                        edited_labels=edited_labels,
                        edited_cast_candidates=edited_cast_candidates,
                        view_target_kind=queue_state.target_kind,
                        queue_state=queue_state,
                        force_manual=segments_source == "manual",
                    ),
                    status=400,
                )
            if form.get("after") == "next":
                manual_next = form.get("manual_next") == "needs_manual"
                if manual_next:
                    next_clip_id = self.library.next_needs_manual_clip_id(
                        clip_id,
                        target_kind=queue_state.target_kind,
                        queue_filters=queue_state.filters,
                    )
                else:
                    next_clip_id = self.library.next_unreviewed_clip_id(
                        clip_id,
                        target_kind=queue_state.target_kind,
                        queue_filters=queue_state.filters,
                    )
                if next_clip_id and next_clip_id != clip_id:
                    next_location = self._target_path(
                        next_clip_id,
                        queue_state=queue_state,
                    )
                    if manual_next:
                        next_location += ("&" if "?" in next_location else "?") + "manual=1"
                    return self._redirect(
                        next_location
                    )
                queue_params = {
                    "scope": "needs_manual" if manual_next else "active"
                }
                queue_params.update(queue_state.query_params())
                queue_params["notice"] = (
                    "Дальше нет целей, требующих ручной привязки, по выбранным фильтрам."
                    if manual_next
                    and (queue_state.target_kind or queue_state.filters.active_count)
                    else (
                        "Дальше нет непроверенных целей по выбранным фильтрам."
                        if queue_state.target_kind or queue_state.filters.active_count
                        else (
                            "Все цели, требующие ручной привязки, обработаны."
                            if manual_next
                            else "Все доступные цели проверены."
                        )
                    )
                )
                return self._redirect(f"/queue?{urlencode(queue_params)}")
            return self._redirect(
                self._target_path(
                    clip_id,
                    queue_state=queue_state,
                    notice="Проверка сохранена.",
                )
            )
        raise AnnotationNotFoundError(f"route not found: {path}")

    def handle_request(
        self,
        method: str,
        target: str,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> WebResponse:
        parsed = urlparse(target)
        path = unquote(parsed.path)
        query_pairs = parse_qs(parsed.query, keep_blank_values=True)
        query = {key: values[-1] if values else "" for key, values in query_pairs.items()}
        normalized_headers = {
            key.lower(): value for key, value in (headers or {}).items()
        }
        is_api = path.startswith("/api/")
        try:
            if method == "GET":
                response = self._dispatch_get(path, query)
                return self._apply_audio_range(
                    response, normalized_headers.get("range")
                )
            if method == "POST":
                content_type = normalized_headers.get("content-type", "")
                if content_type.lower().startswith("multipart/form-data"):
                    form = self._parse_multipart_body(body, content_type)
                    return self._dispatch_multipart(path, form)
                if len(body) > 2 * 1024 * 1024:
                    raise AnnotationError("request body is too large")
                return self._dispatch_post(path, body, normalized_headers)
            return self._html(
                _page("Метод не поддерживается", '<div class="error">Method not allowed</div>'),
                status=int(HTTPStatus.METHOD_NOT_ALLOWED),
            )
        except Exception as exc:
            return self._error_response(exc, json_response=is_api)

    def handle_request_stream(
        self,
        method: str,
        target: str,
        stream: Any,
        content_length: int,
        headers: dict[str, str] | None = None,
    ) -> WebResponse:
        """Handle an HTTP request whose multipart body is streamed from the socket."""
        parsed = urlparse(target)
        path = unquote(parsed.path)
        normalized_headers = {
            key.lower(): value for key, value in (headers or {}).items()
        }
        is_api = path.startswith("/api/")
        content_type = normalized_headers.get("content-type", "")
        try:
            if method != "POST" or not content_type.lower().startswith("multipart/form-data"):
                return self._error_response(
                    AnnotationError("streaming body is supported only for multipart POST"),
                    json_response=is_api,
                )
            if content_length <= 0:
                raise AnnotationError("multipart upload is empty")
            form = parse_multipart_stream(
                stream,
                content_length,
                content_type,
                temp_dir=self.library.workspace / ".upload-tmp",
            )
            return self._dispatch_multipart(path, form)
        except Exception as exc:
            return self._error_response(exc, json_response=is_api)


class AnnotationRequestHandler(BaseHTTPRequestHandler):
    server: "AnnotationServer"

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[annotation-app] {self.address_string()} - {format % args}", flush=True)

    @property
    def application(self) -> AnnotationApplication:
        return self.server.application

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise AnnotationError("invalid Content-Length") from exc
        if length < 0 or length > 2 * 1024 * 1024:
            raise AnnotationError("request body is too large")
        return self.rfile.read(length) if length else b""

    def _serve(self, method: str) -> None:
        content_type = self.headers.get("Content-Type", "")
        if method == "POST" and content_type.lower().startswith("multipart/form-data"):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0:
                    raise AnnotationError("invalid Content-Length")
                response = self.application.handle_request_stream(
                    method,
                    self.path,
                    self.rfile,
                    length,
                    headers=dict(self.headers.items()),
                )
            except (AnnotationError, ValueError) as exc:
                response = self.application._error_response(  # noqa: SLF001
                    exc, json_response=self.path.startswith("/api/")
                )
            self._send_response(response)
            return
        try:
            body = self._read_body()
        except AnnotationError as exc:
            response = self.application._error_response(  # noqa: SLF001 - local adapter
                exc, json_response=self.path.startswith("/api/")
            )
        else:
            response = self.application.handle_request(
                method,
                self.path,
                body=body,
                headers=dict(self.headers.items()),
            )
        self._send_response(response)

    def _send_response(self, response: WebResponse) -> None:
        try:
            self.send_response(response.status)
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(response.body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.end_headers()
            if response.body:
                self.wfile.write(response.body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._serve("GET")

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._serve("POST")


class AnnotationServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], library: AnnotationLibrary) -> None:
        self.library = library
        self.application = AnnotationApplication(library)
        super().__init__(server_address, AnnotationRequestHandler)


def create_server(
    library: AnnotationLibrary,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> AnnotationServer:
    return AnnotationServer((host, port), library)


def serve(
    library: AnnotationLibrary,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    server = create_server(library, host=host, port=port)
    actual_host, actual_port = server.server_address[:2]
    display_host = host if host not in ("0.0.0.0", "::") else actual_host
    print(
        f"Annotation app: http://{display_host}:{actual_port}/ "
        f"(workspace: {library.workspace}, manifests: {library.manifests_dir})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
