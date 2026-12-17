"""Standard-library local web application for the annotation library."""

from __future__ import annotations

import html
import json
import sys
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlencode, urlparse

from .library import AnnotationLibrary
from .models import AnnotationError, AnnotationImportError, AnnotationNotFoundError


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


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


def _format_seconds(value: Any) -> str:
    if value is None:
        return "?"
    try:
        return f"{float(value):.3f} s"
    except (TypeError, ValueError):
        return str(value)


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
input[type=text], input[type=number], textarea {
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
      <a href="/queue">Очередь</a>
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
<p><a class="button" href="/import">Импортировать выравнивание</a>
<a class="button secondary" href="/queue">Открыть очередь</a></p>
<div class="grid">
  <div class="stat"><div class="value">{_esc(counts['queue_items'])}</div><div class="label">В активной очереди</div></div>
  <div class="stat"><div class="value">{_esc(counts['active_reviewed'])}</div><div class="label">Проверено в очереди</div></div>
  <div class="stat"><div class="value">{_esc(counts['not_found'])}</div><div class="label">Not found в текущей версии</div></div>
  <div class="stat"><div class="value">{_esc(counts['trimmed'])}</div><div class="label">С обрезанным краем</div></div>
  <div class="stat"><div class="value">{_esc(counts['cross_file'])}</div><div class="label">Через стык файлов</div></div>
  <div class="stat"><div class="value">{_esc(counts['proposal_changed'])}</div><div class="label">Изменённых предложений</div></div>
</div>
<h2>Тома</h2>
{volumes_table}
<h2>Записи</h2>
{recordings_table}
<h2>Последние импорты выравнивания</h2>
{runs_table}
"""
    return _page("Библиотека", body, notice=notice)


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
      <input id="volume_id" name="volume_id" type="text" required value="{_esc(values.get('volume_id', 'vol-2'))}" placeholder="vol-2">
    </div>
    <div class="field">
      <label for="volume_number">Номер тома</label>
      <input id="volume_number" name="volume_number" type="number" min="1" required value="{_esc(values.get('volume_number', '2'))}">
    </div>
    <div class="field">
      <label for="volume_title">Название тома</label>
      <input id="volume_title" name="volume_title" type="text" value="{_esc(values.get('volume_title', 'Том 2'))}">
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


def _segment_summary(item: dict[str, Any]) -> str:
    if not item["segments"]:
        if item["proposal_status"] == "not_found":
            return f"not_found: {item.get('proposal_reason') or 'unspecified'}"
        return "нет интервалов"
    names = item.get("audio_files") or []
    parts = []
    for index, segment in enumerate(item["segments"]):
        name = Path(names[index]).name if index < len(names) and names[index] else segment["source_audio_id"]
        parts.append(
            f"{name}: {_format_seconds(segment['start_sec'])}–{_format_seconds(segment['end_sec'])}"
        )
    return "<br>".join(_esc(part) for part in parts)


def _render_queue(
    library: AnnotationLibrary,
    query: dict[str, str],
) -> bytes:
    scope = query.get("scope", "active")
    if scope not in {"active", "retained", "changed", "reviewed", "all"}:
        scope = "active"
    volume_id = query.get("volume_id") or None
    recording_id = query.get("recording_id") or None
    try:
        offset = max(0, int(query.get("offset", "0")))
    except ValueError:
        offset = 0
    try:
        limit = min(200, max(1, int(query.get("limit", "50"))))
    except ValueError:
        limit = 50
    try:
        queue_data = library.list_queue(
            scope=scope,
            volume_id=volume_id,
            recording_id=recording_id,
            limit=limit,
            offset=offset,
        )
    except AnnotationError as exc:
        return _page("Очередь", f'<div class="error">{_esc(exc)}</div>')

    def scope_link(label: str, key: str) -> str:
        params = {"scope": key}
        if volume_id:
            params["volume_id"] = volume_id
        if recording_id:
            params["recording_id"] = recording_id
        params["limit"] = str(limit)
        active = " active" if key == scope else ""
        return f'<a class="button secondary{active}" href="/queue?{urlencode(params)}">{_esc(label)}</a>'

    rows_html = []
    for item in queue_data["items"]:
        badges = []
        if item["reviewed"]:
            badges.append(_badge(f"reviewed r{item['review_revision']}", "ok"))
        else:
            badges.append(_badge("unreviewed", "neutral"))
        if item["proposal_changed"]:
            badges.append(_badge("proposal changed", "warn"))
        if not item["queue_eligible"]:
            badges.append(_badge(item["latest_state"], "bad"))
        if item["start_trimmed"]:
            badges.append(_badge("start trimmed", "info"))
        if item["end_trimmed"]:
            badges.append(_badge("end trimmed", "info"))
        if item["cross_file"]:
            badges.append(_badge("cross-file", "info"))
        position = item.get("queue_position") or "—"
        target_href = f"/targets/{quote(item['clip_id'])}"
        rows_html.append(
            "<tr>"
            f"<td>{_esc(position)}</td>"
            f"<td><a class=\"mono\" href=\"{target_href}\">{_esc(item['target_id'])}</a>"
            f"<div>{''.join(badges)}</div></td>"
            f"<td>{_esc(item['snippet'])}</td>"
            f"<td><span class=\"mono\">{_esc(item['volume_id'])}</span>"
            f"<div>{_esc(item['section_title'] or item['section_id'])}</div>"
            f"<div class=\"muted\">{_esc(item['recording_id'])}</div></td>"
            f"<td>{_segment_summary(item)}</td>"
            f"<td><a href=\"{target_href}\">Открыть</a></td>"
            "</tr>"
        )
    table_html = (
        "<div class=\"panel\"><table><thead><tr><th>#</th><th>Цель</th><th>Текст</th>"
        "<th>Том / раздел / запись</th><th>Интервалы</th><th></th></tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
        if rows_html
        else '<div class="panel muted">В выбранной области нет записей.</div>'
    )
    total = queue_data["total"]
    pager_parts = []
    if offset > 0:
        prev_params = {"scope": scope, "offset": str(max(0, offset - limit)), "limit": str(limit)}
        if volume_id:
            prev_params["volume_id"] = volume_id
        if recording_id:
            prev_params["recording_id"] = recording_id
        pager_parts.append(f'<a class="button secondary" href="/queue?{urlencode(prev_params)}">← Назад</a>')
    if offset + limit < total:
        next_params = {"scope": scope, "offset": str(offset + limit), "limit": str(limit)}
        if volume_id:
            next_params["volume_id"] = volume_id
        if recording_id:
            next_params["recording_id"] = recording_id
        pager_parts.append(f'<a class="button secondary" href="/queue?{urlencode(next_params)}">Вперёд →</a>')
    pager_parts.append(
        f'<span class="muted">Показано {offset + 1 if total else 0}–{min(offset + limit, total)} из {total}</span>'
    )
    body = f"""
<h1>Очередь проверки</h1>
<p class="muted">Область: <span class="mono">{_esc(scope)}</span>
{(' · том ' + _esc(volume_id)) if volume_id else ''}
{(' · запись ' + _esc(recording_id)) if recording_id else ''}</p>
<div class="grid">
  <div class="stat"><div class="value">{_esc(queue_data['active_total'])}</div><div class="label">В активной очереди</div></div>
  <div class="stat"><div class="value">{_esc(queue_data['reviewed_total'])}</div><div class="label">Проверено</div></div>
  <div class="stat"><div class="value">{_esc(queue_data['unreviewed_total'])}</div><div class="label">Осталось</div></div>
</div>
<p class="pager">{''.join(scope_link(label, key) for label, key in [('Активная', 'active'), ('Сохранённые / not found', 'retained'), ('Изменённые предложения', 'changed'), ('Проверенные', 'reviewed'), ('Все', 'all')])}</p>
{table_html}
<div class="pager">{''.join(pager_parts)}</div>
"""
    return _page("Очередь", body)


def _render_segment_table(segments: list[dict[str, Any]], *, raw_segments: list[dict[str, Any]] | None = None) -> str:
    if not segments:
        return '<p class="muted">Интервалов нет.</p>'
    raw_segments = raw_segments or []
    rows = []
    for index, segment in enumerate(segments):
        raw = raw_segments[index] if index < len(raw_segments) and isinstance(raw_segments[index], dict) else {}
        audio_file = raw.get("audio_file") or segment.get("local_path") or segment.get("audio_file") or ""
        file_name = segment.get("file_name") or Path(str(audio_file)).name
        source_id = segment.get("source_audio_id") or "—"
        duration = segment.get("duration_seconds")
        rows.append(
            "<tr>"
            f"<td>{index + 1}</td>"
            f"<td><span class=\"mono\">{_esc(file_name or audio_file)}</span>"
            f"<div class=\"muted mono\">{_esc(audio_file)}</div></td>"
            f"<td class=\"mono\">{_esc(source_id)}</td>"
            f"<td class=\"mono\">{_format_seconds(segment.get('start_sec'))} – {_format_seconds(segment.get('end_sec'))}</td>"
            f"<td>{_format_seconds(duration)}</td>"
            f"<td>{_esc(segment.get('availability') or '—')}</td>"
            "</tr>"
        )
    return (
        "<table class=\"segments\"><thead><tr><th>#</th><th>Файл</th><th>Source ID</th>"
        "<th>Интервал</th><th>Длительность файла</th><th>Доступность</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _render_target(detail: dict[str, Any], notice: str | None = None) -> bytes:
    clip = detail["clip"]
    section = detail["section"]
    target = detail["target"]
    neighbors = detail["neighbors"]
    proposal = detail["current_proposal"]
    review = detail["review"]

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
    if detail["proposal_changed"]:
        badges.append(_badge("proposal changed", "warn"))
    if proposal and proposal["start_trimmed"]:
        badges.append(_badge("start trimmed", "info"))
    if proposal and proposal["end_trimmed"]:
        badges.append(_badge("end trimmed", "info"))
    if proposal and len(proposal["segments"]) > 1:
        badges.append(_badge("cross-file", "info"))

    warnings = []
    if clip["latest_state"] == "not_found":
        warnings.append(
            f'<div class="warning">Последнее выравнивание не нашло эту цель: '
            f'<span class="mono">{_esc(proposal.get("reason") if proposal else "")}</span>. '
            "Запись и сохранённая проверка оставлены в библиотеке.</div>"
        )
    if clip["latest_state"] == "absent":
        warnings.append(
            '<div class="warning">Цель отсутствует в последнем импортированном выравнивании для '
            "её раздела. Сохранённые данные и проверка не удалены.</div>"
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

    if review:
        review_segment_details = review["segment_details"]
        review_action = ""
        if detail["proposal_changed"] and detail["queue"]["eligible"]:
            review_action = f"""
<form class="inline-form" method="post" action="/targets/{quote(clip['clip_id'])}/review">
  <button type="submit" class="secondary">Принять текущее предложение как проверенное</button>
</form>
"""
        review_html = f"""
<div class="panel">
  <h2>Сохранённая проверка</h2>
  <p><strong>revision {_esc(review['review_revision'])}</strong> · {_esc(review['review_status'])} ·
  basis <span class="mono">{_esc(review['basis_proposal_id'])}</span></p>
  {_render_segment_table(review_segment_details)}
  <p class="muted">role_id={_esc(review['role_id'] or '—')} · actor_id={_esc(review['actor_id'] or '—')} ·
  scene_id={_esc(review['scene_id'] or '—')}</p>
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
        review_action = ""
        if detail["queue"]["eligible"]:
            review_action = f"""
<form method="post" action="/targets/{quote(clip['clip_id'])}/review">
  <button type="submit">Отметить проверенным (оставить текущие границы)</button>
</form>
"""
        review_html = f"""
<div class="panel">
  <h2>Проверка</h2>
  <p class="muted">Запись ещё не проверена. В этапе 1 можно сохранить текущее предложение как основу проверки; воспроизведение и правка границ появятся в этапе 2.</p>
  {review_action}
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

    body = f"""
<p><a href="/queue">← К очереди</a></p>
<h1><span class="mono">{_esc(clip['target_id'])}</span></h1>
<div>{''.join(badges)}</div>
{''.join(warnings)}
<div class="panel">
  <div class="meta-grid">
    <div><dt>clip_id</dt><dd class="mono">{_esc(clip['clip_id'])}</dd></div>
    <div><dt>target_kind</dt><dd>{_esc(clip['target_kind'])}</dd></div>
    <div><dt>Том</dt><dd>{_esc(clip['volume_number'])} · {_esc(clip['volume_id'])} · {_esc(clip['volume_title'])}</dd></div>
    <div><dt>Раздел</dt><dd>{_esc(section['section_ordinal'])} · {_esc(section['section_id'])} · {_esc(section['title'] or section['section_kind'] or '')}</dd></div>
    <div><dt>Запись</dt><dd>{_esc(clip['recording_id'])} · {_esc(clip['recording_title'])}</dd></div>
    <div><dt>Версия текста</dt><dd class="mono">{_esc(clip['text_revision'])} {'' if clip['text_is_current'] else '(архивная)'}</dd></div>
    <div><dt>Позиция в очереди</dt><dd>{_esc(detail['queue']['position'] if detail['queue']['position'] is not None else '—')}</dd></div>
    <div><dt>Последний запуск</dt><dd class="mono">{_esc(clip['last_alignment_run_id'])}</dd></div>
  </div>
</div>
<h2>Текст абзаца</h2>
{previous_html}
<div class="paragraph">{_esc(target['text_before'])}<mark>{_esc(target['highlighted_text'])}</mark>{_esc(target['text_after'])}</div>
<p class="muted">Абзац <span class="mono">{_esc(detail['paragraph']['paragraph_id'])}</span>,
смещение <span class="mono">{target['offset_start']}–{target['offset_end']}</span>.
Структурный абзац: <span class="mono">{_esc(detail['paragraph']['paragraph_id'])}</span>.</p>
{next_html}
{proposal_body}
{review_html}
{basis_html}
{history_html}
"""
    return _page(clip["target_id"], body, notice=notice)


@dataclass
class WebResponse:
    status: int
    body: bytes
    content_type: str
    headers: dict[str, str] = field(default_factory=dict)


class AnnotationApplication:
    """Socket-independent request routing shared by the HTTP server and tests."""

    def __init__(self, library: AnnotationLibrary) -> None:
        self.library = library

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
    def _parse_form(body: bytes) -> dict[str, str]:
        try:
            decoded = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AnnotationError("form body must be UTF-8") from exc
        parsed = parse_qs(decoded, keep_blank_values=True)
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
        if path in ("/", "/library"):
            return self._html(_render_library(self.library, notice=query.get("notice")))
        if path == "/import":
            return self._html(_render_import_form())
        if path == "/queue":
            return self._html(_render_queue(self.library, query))
        if path == "/api/library/summary":
            return self._json(self.library.summary())
        if path in ("/api/library/queue", "/api/queue"):
            scope = query.get("scope", "active")
            limit_raw = query.get("limit")
            offset_raw = query.get("offset")
            limit = int(limit_raw) if limit_raw is not None else 50
            offset = int(offset_raw) if offset_raw is not None else 0
            return self._json(
                self.library.list_queue(
                    scope=scope,
                    volume_id=query.get("volume_id") or None,
                    recording_id=query.get("recording_id") or None,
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
        if path.startswith("/api/targets/"):
            return self._json(self.library.get_clip(path.removeprefix("/api/targets/")))
        if path.startswith("/targets/"):
            detail = self.library.get_clip(path.removeprefix("/targets/"))
            return self._html(_render_target(detail, notice=query.get("notice")))
        raise AnnotationNotFoundError(f"route not found: {path}")

    def _dispatch_post(
        self,
        path: str,
        body: bytes,
        headers: dict[str, str],
    ) -> WebResponse:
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
        if path.startswith("/api/reviews/"):
            clip_id = path.removeprefix("/api/reviews/")
            payload = self._parse_json(body)
            return self._json(
                self.library.save_review(
                    clip_id,
                    segments=payload.get("segments"),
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
        if path.startswith("/targets/") and path.endswith("/review"):
            clip_id = path.removeprefix("/targets/").removesuffix("/review")
            self.library.save_review(clip_id)
            return self._redirect(
                f"/targets/{quote(clip_id)}?{urlencode({'notice': 'Проверка сохранена.'})}"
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
                return self._dispatch_get(path, query)
            if method == "POST":
                if len(body) > 2 * 1024 * 1024:
                    raise AnnotationError("request body is too large")
                return self._dispatch_post(path, body, normalized_headers)
            return self._html(
                _page("Метод не поддерживается", '<div class="error">Method not allowed</div>'),
                status=int(HTTPStatus.METHOD_NOT_ALLOWED),
            )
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
        self.send_response(response.status)
        self.send_header("Content-Type", response.content_type)
        self.send_header("Content-Length", str(len(response.body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in response.headers.items():
            self.send_header(key, value)
        self.end_headers()
        if response.body:
            self.wfile.write(response.body)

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
