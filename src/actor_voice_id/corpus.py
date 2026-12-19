"""Materialize the versioned actor training split from reviewed audio intervals."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from .artifacts import sha256_file, write_json, write_jsonl


STRONG_EFFECTS = {"strong_effect", "strong_effects"}
REVIEW_FLAGS = {
    "incomplete_words", "overlapping_speakers", "text_mismatch",
    "uncertain_actor", "uncertain_role",
}


def _snapshot_path(spec: dict) -> Path:
    path = Path(spec["path"])
    if sha256_file(path) != spec["sha256"]:
        raise ValueError(f"Snapshot changed: {path}. Review and version the split plan.")
    return path


def _read_snapshot(spec: dict) -> list[dict]:
    with _snapshot_path(spec).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _recording_offsets(sources: dict[str, dict]) -> dict[tuple[str, str], float]:
    recordings = defaultdict(list)
    for source_id, source in sources.items():
        for member in source["recordings"]:
            recordings[member["recording_id"]].append((member["position"], source_id))
    offsets = {}
    for recording, parts in recordings.items():
        offset = 0.0
        for _, source_id in sorted(parts):
            offsets[recording, source_id] = offset
            duration = sources[source_id]["duration_seconds"]
            offset += duration if duration is not None else math.inf
    return offsets


def _assign_blocks(rows: list[dict], gap: float) -> None:
    """Keep nearby reviewed intervals and pieces of each paragraph together."""
    rows.sort(key=lambda r: (r["recording_id"], r["timeline_start"], r["clip_id"]))
    paragraph_end = {}
    for row in rows:
        key = row["recording_id"], row["paragraph_id"]
        paragraph_end[key] = max(paragraph_end.get(key, 0.0), row["timeline_end"])

    last_recording = None
    block_end = -math.inf
    block = None
    for row in rows:
        recording = row["recording_id"]
        if recording != last_recording or row["timeline_start"] > block_end + gap:
            block = row["clip_id"]
            block_end = -math.inf
        row["block_id"] = block
        block_end = max(block_end, paragraph_end[recording, row["paragraph_id"]])
        last_recording = recording


def _training_intervals(row: dict, crop: dict | None) -> list[dict]:
    original = row["segments"]
    if crop is None:
        return original
    if len(original) != 1:
        raise ValueError(f"Expected a single segment for crop {row['clip_id']}")
    source = original[0]
    start, end = crop["start_sec"], crop["end_sec"]
    if not source["start_sec"] <= start < end <= source["end_sec"]:
        raise ValueError(f"Crop outside review bounds: {row['clip_id']}")
    return [{**source, "start_sec": start, "end_sec": end}]


def _prepare_rows(reviews: list[dict], sources: dict[str, dict], plan: dict) -> list[dict]:
    offsets = _recording_offsets(sources)
    overlapping_ids = set(plan["overlapping_clip_ids"])
    crops = plan["training_crops"]
    recordings_by_hash = {}
    rows = []
    for review in reviews:
        clip_id = review["clip_id"]
        recording = review["recording_id"]
        crop = crops.get(clip_id)
        starts, ends, intervals = [], [], []
        for segment in review["segments"]:
            source_id = segment["source_audio_id"]
            source = sources[source_id]
            start, end = segment["start_sec"], segment["end_sec"]
            offset = offsets[recording, source_id]
            if not math.isfinite(offset) or not 0 <= start < end <= source["duration_seconds"]:
                raise ValueError(f"Invalid source interval for {clip_id}")
            content_hash = source["content_sha256"]
            if not content_hash or recordings_by_hash.setdefault(content_hash, recording) != recording:
                raise ValueError(f"Missing or shared audio hash for {clip_id}")
            starts.append(offset + start)
            ends.append(offset + end)
        for segment in _training_intervals(review, crop):
            source = sources[segment["source_audio_id"]]
            intervals.append({
                **segment,
                "audio_path": source["relative_path"],
                "audio_sha256": source["content_sha256"],
            })

        seconds = round(sum(s["end_sec"] - s["start_sec"] for s in intervals), 6)
        tags = set(review["quality_flags"])
        reason = None
        if tags & STRONG_EFFECTS:
            reason = "strong_effect"
        elif (review["review_status"] != "reviewed" or not review["actor_id"]
              or not review["role_id"] or tags & REVIEW_FLAGS):
            reason = "needs_review"
        elif (review["start_trimmed"] or review["end_trimmed"]) and crop is None:
            reason = "trimmed_boundary"
        elif clip_id in overlapping_ids:
            reason = "overlapping_interval"
        elif seconds < plan["min_training_seconds"]:
            reason = "short_interval"

        paragraph = review["target_id"]
        direct_speech = review["target_kind"] == "direct_speech"
        if direct_speech:
            paragraph = paragraph.rsplit("-s", 1)[0]
        rows.append({
            "clip_id": clip_id,
            "review_revision": review["review_revision"],
            "volume_id": review["volume_id"],
            "text_revision": review["text_revision"],
            "recording_id": recording,
            "section_id": review["section_id"],
            "target_id": review["target_id"],
            "target_kind": review["target_kind"],
            "paragraph_id": paragraph,
            "actor_id": review["actor_id"],
            "role_id": review["role_id"],
            "quality_flags": review["quality_flags"],
            "segments": intervals,
            "duration_seconds": seconds,
            "timeline_start": min(starts),
            "timeline_end": max(ends),
            "exclusion_reason": reason,
            "evaluation_eligible": (reason is None and direct_speech and crop is None
                                    and seconds >= plan["min_evaluation_seconds"]),
            **({"training_crop": crop["reason"]} if crop else {}),
        })
    return rows


def _partition(rows: list[dict], plan: dict) -> dict[str, list[dict]]:
    by_id = {r["clip_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate review clip ID")
    seen = set()
    matched = set()
    held_roles = set()
    validation = set(plan["validation_clip_ids"])
    for pair in plan["roles"]:
        actor = pair["actor_id"]
        held_roles.add(pair["new_role_id"])
        for role_key, ids_key, selected in (
            ("seen_role_id", "seen_test_clip_ids", seen),
            ("new_role_id", "new_test_matched_clip_ids", matched),
        ):
            ids = pair[ids_key]
            items = [by_id[clip_id] for clip_id in ids]
            if (len({r["paragraph_id"] for r in items}) != plan["matched_clips_per_actor"]
                    or len(items) != plan["matched_clips_per_actor"]
                    or any(r["actor_id"] != actor or r["role_id"] != pair[role_key] for r in items)):
                raise ValueError(f"Invalid paired test selection for {actor}")
            selected.update(ids)

    if any(not by_id[i]["evaluation_eligible"] for i in seen | matched | validation):
        raise ValueError("A selected evaluation interval failed the quality or duration policy")
    role_block_exceptions = {by_id[i]["block_id"] for i in plan["new_role_block_exceptions"]}
    test_blocks = {by_id[i]["block_id"] for i in seen | matched}
    test_blocks.update(r["block_id"] for r in rows if r["role_id"] in held_roles
                       and r["block_id"] not in role_block_exceptions)
    validation_blocks = {by_id[i]["block_id"] for i in validation}
    if test_blocks & validation_blocks or test_blocks & role_block_exceptions:
        raise ValueError("Planned evaluation blocks conflict")

    result = defaultdict(list)
    for row in rows:
        clip_id = row["clip_id"]
        role = row["role_id"]
        block = row["block_id"]
        reason = row.pop("exclusion_reason")
        evaluation_eligible = row.pop("evaluation_eligible")
        row.pop("timeline_start")
        row.pop("timeline_end")
        if reason == "strong_effect":
            split = "later"
        elif reason is not None:
            split = "excluded"
        elif clip_id in seen:
            split = "test_seen_role"
            row["primary_evaluation"] = True
        elif role in held_roles:
            if block in test_blocks and evaluation_eligible:
                split = "test_new_role"
                row["primary_evaluation"] = clip_id in matched
            else:
                split = "excluded"
                reason = "reserved_role"
        elif clip_id in validation:
            split = "validation"
        elif block in test_blocks or block in validation_blocks:
            split = "excluded"
            reason = "evaluation_context"
        else:
            split = "train"
        if reason:
            row["reason"] = reason
        result[split].append(row)
    return dict(result)


def _check_split(splits: dict[str, list[dict]], plan: dict) -> None:
    training = splits["train"]
    train_actors = {r["actor_id"] for r in training}
    annotations = defaultdict(list)
    for rows in splits.values():
        for row in rows:
            if row["actor_id"]:
                annotations[row["actor_id"]].append(row)
    effects_only = {a for a, rr in annotations.items() if all(r.get("reason") == "strong_effect" for r in rr)}
    if set(annotations) - train_actors != effects_only:
        raise ValueError(f"Unexpected actors missing from train: {set(annotations) - train_actors - effects_only}")

    train_roles = defaultdict(list)
    for row in training:
        train_roles[row["actor_id"], row["role_id"]].append(row)
    for row in splits["validation"]:
        if (row["actor_id"], row["role_id"]) not in train_roles:
            raise ValueError(f"Unknown validation pair: {row['clip_id']}")
    development_roles = {r["role_id"] for name in ("train", "validation") for r in splits[name]}
    for pair in plan["roles"]:
        same = train_roles[pair["actor_id"], pair["seen_role_id"]]
        if (len({r["paragraph_id"] for r in same}) < plan["min_seen_training_paragraphs"]
                or sum(r["duration_seconds"] for r in same) < plan["min_seen_training_seconds"]
                or pair["new_role_id"] in development_roles):
            raise ValueError(f"Test role leaked or training support is low: {pair['actor_id']}")

    groups = {}
    audio_intervals = defaultdict(list)
    for name in ("train", "validation", "test_seen_role", "test_new_role"):
        group = "test" if name.startswith("test_") else name
        for row in splits[name]:
            if groups.setdefault(row["block_id"], group) != group:
                raise ValueError(f"Block leaked between splits: {row['block_id']}")
            if row.get("training_crop") and name != "train":
                raise ValueError(f"Training crop assigned outside train: {row['clip_id']}")
            for interval in row["segments"]:
                audio_intervals[interval["audio_sha256"]].append((
                    interval["start_sec"], interval["end_sec"], group, row["clip_id"],
                ))
    for intervals in audio_intervals.values():
        intervals.sort()
        for previous, current in zip(intervals, intervals[1:]):
            gap = current[0] - previous[1]
            if gap < 0 or (previous[2] != current[2] and gap <= plan["block_gap_seconds"]):
                raise ValueError(f"Audio intervals overlap or are too close: {previous[3]}, {current[3]}")


def build(plan_path: Path, output: Path) -> dict:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    review_specs = plan["reviews"]
    if isinstance(review_specs, dict):
        review_specs = [review_specs]
    reviews = [row for spec in review_specs for row in _read_snapshot(spec)]
    sources = {r["source_audio_id"]: r for r in _read_snapshot(plan["sources"])}
    rows = _prepare_rows(reviews, sources, plan)
    _assign_blocks(rows, plan["block_gap_seconds"])
    splits = _partition(rows, plan)
    _check_split(splits, plan)

    counts = Counter(r["actor_id"] for r in splits["train"])
    class_ids = {actor: i for i, actor in enumerate(sorted(counts))}
    if "identity_catalog" in plan:
        labels = json.loads(_snapshot_path(plan["identity_catalog"]).read_text(encoding="utf-8"))
        actor_names, role_names = labels["actors"], labels["roles"]
    else:
        with sqlite3.connect(Path(plan["identity_database"]).resolve().as_uri() + "?mode=ro", uri=True) as db:
            actor_names = dict(db.execute("SELECT actor_id, display_name FROM actors"))
            role_names = dict(db.execute("SELECT role_id, display_name FROM roles"))
    annotated_actors = {r["actor_id"] for r in reviews if r["actor_id"]}
    annotated_roles = {r["role_id"] for r in reviews if r["role_id"]}
    if annotated_actors - actor_names.keys():
        raise ValueError("The actor catalog is missing annotated actor IDs")
    if annotated_roles - role_names.keys():
        raise ValueError("The role catalog is missing annotated role IDs")
    for split, items in splits.items():
        for row in items:
            actor = row["actor_id"]
            row["actor_index"] = class_ids.get(actor)
            if split == "train":
                row["loss_weight"] = len(items) / (len(counts) * counts[actor])
        write_jsonl(items, str(output / f"{split}.jsonl"))

    labels_path = output / "labels.json"
    write_json({
        "schema_version": 1,
        "actors": {actor: actor_names[actor] for actor in annotated_actors},
        "roles": {role: role_names[role] for role in annotated_roles},
    }, str(labels_path))

    metadata = {
        "schema_version": 1,
        "experiment": plan["experiment"],
        "plan": {"path": str(plan_path), "sha256": sha256_file(plan_path)},
        "reviews": plan["reviews"],
        "sources": plan["sources"],
        "labels": {"path": labels_path.name, "sha256": sha256_file(labels_path)},
        "training_seed": plan["training_seed"],
        "block_gap_seconds": plan["block_gap_seconds"],
        "min_training_seconds": plan["min_training_seconds"],
        "min_evaluation_seconds": plan["min_evaluation_seconds"],
        "matched_clips_per_actor": plan["matched_clips_per_actor"],
        "min_seen_training_paragraphs": plan["min_seen_training_paragraphs"],
        "min_seen_training_seconds": plan["min_seen_training_seconds"],
        "roles": plan["roles"],
        "loss_weight_policy": "train_clip_count / (actor_class_count * clips_for_this_actor)",
        "actor_classes": [
            {"actor_index": i, "actor_id": a, "actor": actor_names[a], "train_clips": counts[a]}
            for a, i in class_ids.items()
        ],
        "actors_only_in_later": [
            {"actor_id": a, "actor": actor_names[a]} for a in sorted(annotated_actors - counts.keys())
        ],
        "partitions": {
            name: {
                "clips": len(items),
                "actors": len({r["actor_id"] for r in items if r["actor_id"]}),
                "seconds": round(sum(r["duration_seconds"] for r in items), 3),
                "primary_evaluation_clips": sum(r.get("primary_evaluation", False) for r in items),
                "sha256": sha256_file(output / f"{name}.jsonl"),
            }
            for name, items in splits.items()
        },
    }
    write_json(metadata, str(output / "metadata.json"))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = build(args.plan, args.output)
    print(", ".join(f"{name}={stats['clips']}" for name, stats in metadata["partitions"].items()))


if __name__ == "__main__":
    main()
