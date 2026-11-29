# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Showrunner Director Mode (Phase 1-3): additive production bible, scenes, timecoded shot tracks,
visual pre-production (storyboards/keyframes/reference advisor), deterministic timing/continuity/capability
validators, autonomy-gated staged proposals with diffs, and scoped LLM context assembly."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import re
from typing import Any

from . import production as model
from . import templates

AUTONOMY_MODES = ("supervised", "collaborative", "autonomous")
REPETITION_MODES = ("once", "hold", "continuous", "repeat")
CONTINUITY_MODES = ("continuous", "cut", "time_jump")
AUDIO_CUE_KINDS = ("music", "vocals", "dialogue", "sfx")
BIBLE_DOMAINS = ("environments", "props", "continuity_rules")
BIBLE_PREFIXES = {"environments": "e", "props": "p", "continuity_rules": "r"}
TRACK_KEYS = ("actions", "camera_track", "expression_track", "audio_track")
TRACK_PREFIXES = {"actions": "a", "camera_track": "cm", "expression_track": "ex", "audio_track": "au"}
PREVIS_SLOTS = ("storyboard", "start_keyframe", "end_keyframe")
PREVIS_TIERS = ("rough", "refined")
STATE_ENV_FIELDS = ("environment_id", "lighting", "weather")
STATE_CHAR_FIELDS = ("location", "orientation", "posture", "expression", "limbs", "wardrobe", "props_held", "motion")
_INTERACTION_RE = re.compile(
    r"\b(grab|grabs|grabbing|hold|holds|holding|hand|hands|handing|pick|picks|picking|touch|touches|touching|"
    r"open|opens|opening|close|closes|pour|pours|catch|catches|throw|throws|push|pushes|pull|pulls|"
    r"hug|hugs|embrace|embraces|shake|shakes|lift|lifts|place|places|pass|passes|carry|carries|drink|drinks|"
    r"weapon|sword|gun|cup|glass|door|key|phone|book|letter|knife|ring|prop)\b",
    re.I,
)

AUTONOMY_POLICY = {
    "major_direction": {"supervised": "user", "collaborative": "user", "autonomous": "ai"},
    "character_design": {"supervised": "user", "collaborative": "user", "autonomous": "ai"},
    "shot_composition": {"supervised": "user", "collaborative": "ai", "autonomous": "ai"},
    "minor_beat_edit": {"supervised": "user", "collaborative": "ai", "autonomous": "ai"},
    "final_authorization": {"supervised": "user", "collaborative": "user", "autonomous": "user"},
}


def _finite_seconds(value: Any, label: str) -> float:
    val = model._seconds(value, label)
    if val is None or not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
        raise model.OperationError(f"{label} must be a finite number in seconds, got {value!r}.")
    return round(float(val), 3)


def _next_prefixed_id(prefix: str, items: list[dict[str, Any]]) -> str:
    used = {str(item.get("id") or "") for item in items if isinstance(item, dict)}
    n = 1
    while f"{prefix}{n}" in used:
        n += 1
    return f"{prefix}{n}"


# --------------------------------------------------------------------------------------------------
# Schema Normalization (backward-compatible with SCHEMA = 1)
# --------------------------------------------------------------------------------------------------

def normalize_director_fields(doc: dict[str, Any]) -> None:
    bible = doc.setdefault("bible", {})
    if not isinstance(bible, dict):
        doc["bible"] = bible = {}
    for domain in BIBLE_DOMAINS:
        items = bible.setdefault(domain, [])
        if not isinstance(items, list):
            bible[domain] = items = []
        for item in items:
            if not isinstance(item, dict):
                continue
            item.setdefault("id", _next_prefixed_id(BIBLE_PREFIXES[domain], items))
            if domain == "environments":
                for k, v in {"name": "", "description": "", "layout": "", "lighting": "", "weather": "",
                             "time_of_day": "", "references": [], "locked": False, "approved": False}.items():
                    item.setdefault(k, copy.deepcopy(v))
            elif domain == "props":
                for k, v in {"name": "", "description": "", "owner_cast_id": None, "placement": "",
                             "state": "", "references": [], "locked": False, "approved": False}.items():
                    item.setdefault(k, copy.deepcopy(v))
            elif domain == "continuity_rules":
                for k, v in {"domain": "character", "subject_id": None, "rule": "", "field": "",
                             "expected_value": None, "locked": False, "approved": False}.items():
                    item.setdefault(k, copy.deepcopy(v))

    scenes = doc.setdefault("scenes", [])
    if not isinstance(scenes, list):
        doc["scenes"] = scenes = []
    for scene in scenes:
        if not isinstance(scene, dict):
            continue
        scene.setdefault("id", _next_prefixed_id("sc", scenes))
        for k, v in {"title": "", "summary": "", "environment_id": None, "lighting": "", "weather": "",
                     "time_of_day": "", "locked": False, "approved": False}.items():
            scene.setdefault(k, copy.deepcopy(v))

    proposals = doc.setdefault("proposals", [])
    if not isinstance(proposals, list):
        doc["proposals"] = proposals = []
    for prop in proposals:
        if not isinstance(prop, dict):
            continue
        prop.setdefault("id", _next_prefixed_id("pr", proposals))
        for k, v in {"created": model.now(), "by": "deepy", "scope": {"level": "project"}, "summary": "",
                     "category": "shot_composition", "base_revision": doc.get("revision", 0), "ops": [],
                     "diffs": [], "status": "pending"}.items():
            prop.setdefault(k, copy.deepcopy(v))

    director = doc.setdefault("director", {})
    if director.get("autonomy") not in AUTONOMY_MODES:
        director["autonomy"] = "collaborative"


def _validate_previs_path(path: Any, label: str = "previs.path") -> str:
    text = str(path or "").strip().replace("\\", "/")
    if not text:
        raise model.OperationError(f"{label} must be a non-empty relative path.")
    p = Path(text)
    if not p.parts or p.is_absolute() or ".." in p.parts or text.startswith("/") or ":" in p.parts[0]:
        raise model.OperationError(f"{label} must be a relative path inside the production folder, got {path!r}.")
    return text


def _normalize_previs_slot(slot: str, raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    path = str(raw.get("path") or "").strip().replace("\\", "/")
    if not path:
        return None
    default_tier = "rough" if slot == "storyboard" else "refined"
    tier = raw.get("tier") if raw.get("tier") in PREVIS_TIERS else default_tier
    return {
        "path": path,
        "prompt": str(raw.get("prompt") or ""),
        "tier": tier,
        "kind": str(raw.get("kind") or "image"),
        "approved": bool(raw.get("approved", False)),
        "locked": bool(raw.get("locked", False)),
        "created": str(raw.get("created") or ""),
        "by": str(raw.get("by") or "user"),
        **({"source": copy.deepcopy(raw["source"])} if isinstance(raw.get("source"), dict)
           and isinstance(raw["source"].get("shot"), str) and raw["source"].get("at") in ("start", "end") else {}),
    }


def normalize_director_shot(shot: dict[str, Any]) -> None:
    defaults = {
        "scene_id": None,
        "approved": False,
        "actions": [],
        "camera_track": [],
        "expression_track": [],
        "audio_track": [],
        "start_state": {},
        "end_state": {},
        "continuity_mode": "continuous",
        "intentional_changes": [],
        "clip_plan": [],
        "previs": {"storyboard": None, "start_keyframe": None, "end_keyframe": None, "notes": ""},
    }
    for k, v in defaults.items():
        shot.setdefault(k, copy.deepcopy(v))
    if shot.get("continuity_mode") not in CONTINUITY_MODES:
        shot["continuity_mode"] = "continuous"
    for track_key in TRACK_KEYS:
        if not isinstance(shot.get(track_key), list):
            shot[track_key] = []
        prefix = TRACK_PREFIXES[track_key]
        for item in shot[track_key]:
            if not isinstance(item, dict):
                continue
            item.setdefault("id", _next_prefixed_id(prefix, shot[track_key]))
            item.setdefault("locked", False)
            item.setdefault("approved", False)
            if track_key == "actions":
                item.setdefault("subject", "")
                item.setdefault("action", "")
                item.setdefault("target_pose", "")
                if item.get("repetition") not in REPETITION_MODES:
                    item["repetition"] = "once"
                item.setdefault("notes", "")
            elif track_key == "camera_track":
                item.setdefault("framing", "")
                item.setdefault("movement", "")
                item.setdefault("notes", "")
            elif track_key == "expression_track":
                item.setdefault("subject", "")
                item.setdefault("expression", "")
            elif track_key == "audio_track":
                if item.get("kind") not in AUDIO_CUE_KINDS:
                    item["kind"] = "music"
                item.setdefault("text", "")
                item.setdefault("timing_locked", False)
                item.setdefault("uncertain", False)
    for state_key in ("start_state", "end_state"):
        if not isinstance(shot.get(state_key), dict):
            shot[state_key] = {}
    if not isinstance(shot.get("intentional_changes"), list):
        shot["intentional_changes"] = []
    if not isinstance(shot.get("clip_plan"), list):
        shot["clip_plan"] = []
    previs = shot.get("previs")
    if not isinstance(previs, dict):
        previs = {}
    normalized_previs: dict[str, Any] = {
        slot: _normalize_previs_slot(slot, previs.get(slot)) for slot in PREVIS_SLOTS
    }
    normalized_previs["notes"] = str(previs.get("notes") or "")
    shot["previs"] = normalized_previs


# --------------------------------------------------------------------------------------------------
# Deterministic Timing & Track Validation
# --------------------------------------------------------------------------------------------------

def validate_track_items(shot: dict[str, Any], track_key: str, items: list[dict[str, Any]]) -> None:
    """Hard-validate structural timing and enum constraints for a shot track."""
    duration = float(shot.get("duration_s") or 0.0)
    if not isinstance(items, list):
        raise model.OperationError(f"Shot {shot['id']}: {track_key} must be a list.")
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise model.OperationError(f"Shot {shot['id']}: {track_key}[{idx}] must be an object.")
        item_id = str(item.get("id") or "")
        if item_id:
            if item_id in seen_ids:
                raise model.OperationError(f"Shot {shot['id']}: duplicate {track_key} id {item_id!r}.")
            seen_ids.add(item_id)
        start_s = _finite_seconds(item.get("start_s"), f"{shot['id']}.{track_key}[{idx}].start_s")
        end_s = _finite_seconds(item.get("end_s"), f"{shot['id']}.{track_key}[{idx}].end_s")
        if start_s < 0:
            raise model.OperationError(f"Shot {shot['id']}: {track_key} start_s ({start_s}s) cannot be negative.")
        if end_s <= start_s:
            raise model.OperationError(f"Shot {shot['id']}: {track_key} end_s ({end_s}s) must be greater than start_s ({start_s}s).")
        if duration > 0 and end_s > duration + 1e-6:
            raise model.OperationError(f"Shot {shot['id']}: {track_key} end_s ({end_s}s) exceeds shot duration ({duration:g}s).")
        item["start_s"], item["end_s"] = start_s, end_s
        if track_key == "actions":
            rep = item.get("repetition", "once")
            if rep not in REPETITION_MODES:
                raise model.OperationError(f"Shot {shot['id']}: action repetition must be one of {', '.join(REPETITION_MODES)}, got {rep!r}.")
        elif track_key == "audio_track":
            kind = item.get("kind", "music")
            if kind not in AUDIO_CUE_KINDS:
                raise model.OperationError(f"Shot {shot['id']}: audio_track kind must be one of {', '.join(AUDIO_CUE_KINDS)}, got {kind!r}.")


def validate_shot_tracks(shot: dict[str, Any]) -> list[dict[str, Any]]:
    """Return non-blocking structured warnings for out-of-range beats, semantic track conflicts, density, and clip_plan."""
    warnings: list[dict[str, Any]] = []
    shot_id = shot["id"]
    duration = float(shot.get("duration_s") or 0.0)

    # Out-of-range beats on existing documents (e.g. after duration changes or legacy edits)
    for track_key in TRACK_KEYS:
        for item in shot.get(track_key) or []:
            if not isinstance(item, dict):
                continue
            try:
                start_s = float(item.get("start_s"))
                end_s = float(item.get("end_s"))
            except (TypeError, ValueError):
                warnings.append({
                    "kind": "track_out_of_range", "severity": "warning", "shot": shot_id, "track": track_key,
                    "beat": item.get("id"),
                    "message": f"{shot_id}: {track_key} beat {item.get('id')} has invalid start_s/end_s timing.",
                })
                continue
            if not (math.isfinite(start_s) and math.isfinite(end_s)) or start_s < 0 or end_s <= start_s or (duration > 0 and end_s > duration + 1e-6):
                warnings.append({
                    "kind": "track_out_of_range", "severity": "warning", "shot": shot_id, "track": track_key,
                    "beat": item.get("id"),
                    "message": f"{shot_id}: {track_key} beat {item.get('id')} ({start_s:g}–{end_s:g}s) is outside shot duration ({duration:g}s).",
                })

    # Overlapping actions for the same subject + dense one-time actions
    by_subject: dict[str, list[dict[str, Any]]] = {}
    for act in shot.get("actions") or []:
        subj = str(act.get("subject") or "").strip().casefold() or "_default"
        by_subject.setdefault(subj, []).append(act)
    for subj, acts in by_subject.items():
        ordered = sorted(acts, key=lambda a: (float(a.get("start_s", 0)), float(a.get("end_s", 0))))
        for a, b in zip(ordered, ordered[1:]):
            if float(b["start_s"]) < float(a["end_s"]) - 1e-6:
                warnings.append({
                    "kind": "track_overlap", "severity": "warning", "shot": shot_id, "track": "actions",
                    "beats": [a.get("id"), b.get("id")], "subject": subj if subj != "_default" else "",
                    "message": f"{shot_id}: overlapping actions {a.get('id')} ({a.get('action')}) and {b.get('id')} ({b.get('action')}) at {b['start_s']:g}s.",
                })
        once_acts = [a for a in ordered if a.get("repetition", "once") == "once"]
        if duration > 0 and len(once_acts) > max(2, int(duration / 1.5)):
            warnings.append({
                "kind": "dense_choreography", "severity": "warning", "shot": shot_id, "track": "actions",
                "message": f"{shot_id}: {len(once_acts)} one-time actions in {duration:g}s may exceed model motion precision.",
            })

    # Overlapping camera segments
    cams = sorted(shot.get("camera_track") or [], key=lambda c: (float(c.get("start_s", 0)), float(c.get("end_s", 0))))
    for a, b in zip(cams, cams[1:]):
        if float(b["start_s"]) < float(a["end_s"]) - 1e-6:
            warnings.append({
                "kind": "track_overlap", "severity": "warning", "shot": shot_id, "track": "camera_track",
                "beats": [a.get("id"), b.get("id")],
                "message": f"{shot_id}: overlapping camera segments {a.get('id')} and {b.get('id')} at {b['start_s']:g}s.",
            })

    # Overlapping expression segments per subject
    expr_by_subject: dict[str, list[dict[str, Any]]] = {}
    for ex in shot.get("expression_track") or []:
        subj = str(ex.get("subject") or "").strip().casefold() or "_default"
        expr_by_subject.setdefault(subj, []).append(ex)
    for subj, exs in expr_by_subject.items():
        ordered = sorted(exs, key=lambda e: (float(e.get("start_s", 0)), float(e.get("end_s", 0))))
        for a, b in zip(ordered, ordered[1:]):
            if float(b["start_s"]) < float(a["end_s"]) - 1e-6:
                warnings.append({
                    "kind": "track_overlap", "severity": "warning", "shot": shot_id, "track": "expression_track",
                    "beats": [a.get("id"), b.get("id")],
                    "message": f"{shot_id}: overlapping expressions {a.get('id')} and {b.get('id')} at {b['start_s']:g}s.",
                })

    # Clip plan coverage check
    clip_plan = shot.get("clip_plan") or []
    if clip_plan:
        ordered_clips = sorted(clip_plan, key=lambda c: float(c.get("start_s", 0)))
        covered = sum(max(0.0, float(c.get("end_s", 0)) - float(c.get("start_s", 0))) for c in ordered_clips)
        if abs(covered - duration) > 0.25:
            warnings.append({
                "kind": "clip_plan_mismatch", "severity": "warning", "shot": shot_id,
                "message": f"{shot_id}: clip_plan covers {covered:g}s vs shot duration {duration:g}s.",
            })
        for a, b in zip(ordered_clips, ordered_clips[1:]):
            gap = float(b.get("start_s", 0)) - float(a.get("end_s", 0))
            if abs(gap) > 0.05:
                warnings.append({
                    "kind": "clip_plan_gap", "severity": "warning", "shot": shot_id,
                    "message": f"{shot_id}: clip_plan {'gap' if gap > 0 else 'overlap'} of {abs(gap):g}s between clips.",
                })
    return warnings


# --------------------------------------------------------------------------------------------------
# Deterministic Continuity Validation
# --------------------------------------------------------------------------------------------------

def _intentional_map(shot: dict[str, Any]) -> dict[tuple[str, str], str]:
    result: dict[tuple[str, str], str] = {}
    for entry in shot.get("intentional_changes") or []:
        if not isinstance(entry, dict):
            continue
        subj = str(entry.get("subject") or "").strip()
        field = str(entry.get("field") or "").strip()
        if field:
            result[(subj, field)] = str(entry.get("reason") or "Marked intentional")
    return result


def validate_continuity(doc: dict[str, Any], *, shot_id: str | None = None) -> list[dict[str, Any]]:
    """Detect start/end state mismatches across consecutive shots and bible continuity rules.
    Intentional scene cuts, continuity_mode != 'continuous', and intentional_changes emit severity='info'."""
    findings: list[dict[str, Any]] = []
    included = [s for s in doc.get("shots") or [] if s.get("included", True)]
    rules = (doc.get("bible") or {}).get("continuity_rules") or []

    for idx, curr in enumerate(included):
        if shot_id is not None and curr["id"] != shot_id:
            continue
        intentional = _intentional_map(curr)
        curr_start = curr.get("start_state") or {}
        curr_end = curr.get("end_state") or {}

        # 1) Compare against previous shot's end_state
        if idx > 0:
            prev = included[idx - 1]
            prev_end = prev.get("end_state") or {}
            same_scene = (prev.get("scene_id") == curr.get("scene_id")) if (prev.get("scene_id") or curr.get("scene_id")) else True
            mode = curr.get("continuity_mode") or "continuous"
            if not same_scene:
                findings.append({
                    "kind": "scene_transition", "severity": "info", "shot": curr["id"], "prev_shot": prev["id"],
                    "message": f"{prev['id']} -> {curr['id']}: scene change ({prev.get('scene_id')} -> {curr.get('scene_id')}); continuity reset is intentional.",
                })
            elif mode != "continuous":
                findings.append({
                    "kind": "intentional_cut", "severity": "info", "shot": curr["id"], "prev_shot": prev["id"],
                    "message": f"{prev['id']} -> {curr['id']}: continuity_mode='{mode}'; visual/state jump is intentional.",
                })
            elif prev_end and curr_start:
                for field in STATE_ENV_FIELDS:
                    pv, cv = prev_end.get(field), curr_start.get(field)
                    if pv and cv and pv != cv:
                        reason = intentional.get(("", field)) or intentional.get(("environment", field))
                        findings.append({
                            "kind": "continuity_intentional" if reason else "continuity_mismatch",
                            "severity": "info" if reason else "warning",
                            "shot": curr["id"], "prev_shot": prev["id"], "subject": "environment",
                            "field": field, "expected": pv, "actual": cv,
                            "message": reason or f"{curr['id']}: {field} changed from {pv!r} ({prev['id']} end) to {cv!r} without an intentional cut.",
                            **({} if reason else {"suggestion": f"Align {curr['id']}.start_state.{field} with {prev['id']} or mark it in intentional_changes."}),
                        })
                prev_chars = prev_end.get("characters") if isinstance(prev_end.get("characters"), dict) else {}
                curr_chars = curr_start.get("characters") if isinstance(curr_start.get("characters"), dict) else {}
                for cid in sorted(set(prev_chars) & set(curr_chars)):
                    pstate, cstate = prev_chars.get(cid) or {}, curr_chars.get(cid) or {}
                    if not isinstance(pstate, dict) or not isinstance(cstate, dict):
                        continue
                    for field in STATE_CHAR_FIELDS:
                        pv, cv = pstate.get(field), cstate.get(field)
                        if pv not in (None, "", []) and cv not in (None, "", []) and pv != cv:
                            reason = intentional.get((cid, field)) or intentional.get(("", field))
                            findings.append({
                                "kind": "continuity_intentional" if reason else "continuity_mismatch",
                                "severity": "info" if reason else "warning",
                                "shot": curr["id"], "prev_shot": prev["id"], "subject": cid,
                                "field": field, "expected": pv, "actual": cv,
                                "message": reason or f"{curr['id']}: {cid}.{field} is {cv!r} at start, but {prev['id']} ended with {pv!r}.",
                                **({} if reason else {"suggestion": f"Add a transition action beat or update {curr['id']}.start_state.characters.{cid}.{field}."}),
                            })

        # 2) Check bible continuity rules against start_state & end_state
        for rule in rules:
            field = str(rule.get("field") or "").strip()
            expected = rule.get("expected_value")
            subj = str(rule.get("subject_id") or "").strip()
            if not field or expected in (None, ""):
                continue
            for phase_name, state_obj in (("start_state", curr_start), ("end_state", curr_end)):
                if not isinstance(state_obj, dict) or not state_obj:
                    continue
                if subj:
                    actual = ((state_obj.get("characters") or {}).get(subj) or {}).get(field)
                else:
                    actual = state_obj.get(field)
                if actual not in (None, "", []) and actual != expected:
                    reason = intentional.get((subj, field)) or intentional.get(("", field))
                    findings.append({
                        "kind": "bible_rule_override" if reason else "bible_rule_violation",
                        "severity": "info" if reason else "warning",
                        "shot": curr["id"], "rule_id": rule.get("id"), "subject": subj or "environment",
                        "field": field, "expected": expected, "actual": actual,
                        "message": reason or f"{curr['id']} ({phase_name}): violates bible rule {rule.get('id')} ({rule.get('rule') or field}): expected {expected!r}, got {actual!r}.",
                        **({} if reason else {"suggestion": f"Update {curr['id']}.{phase_name} to {expected!r} or authorize an intentional change."}),
                    })
    return findings


# --------------------------------------------------------------------------------------------------
# Read-Only Backend Capability Checker (Phase 1-2 boundary: zero renders, zero prompt mutations)
# --------------------------------------------------------------------------------------------------

def check_backend_capabilities(doc: dict[str, Any], catalog: list[dict[str, Any]], *, shot_id: str | None = None) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for shot in doc.get("shots") or []:
        if shot_id is not None and shot["id"] != shot_id:
            continue
        template_name = templates.render_template(doc, shot, catalog)
        entry = templates.resolve(catalog, template_name) if catalog else None
        duration = float(shot.get("duration_s") or 0.0)
        actions = shot.get("actions") or []
        camera_track = shot.get("camera_track") or []
        audio_track = shot.get("audio_track") or []

        if entry is None:
            if catalog:
                warnings.append({
                    "kind": "unknown_template", "severity": "warning", "shot": shot["id"],
                    "message": f"{shot['id']}: template {template_name!r} is not in the current model catalog.",
                })
            continue

        # Window / duration check
        largest = entry.get("window_max") or entry.get("longest_frames")
        fps = (entry.get("take_frames") or [0, 1, 0])[2]
        if largest and fps:
            max_s = round(float(largest) / float(fps), 2)
            if duration > max_s + 0.1 and not shot.get("clip_plan"):
                warnings.append({
                    "kind": "duration_exceeds_window", "severity": "warning", "shot": shot["id"],
                    "max_window_s": max_s, "duration_s": duration,
                    "message": f"{shot['id']}: planned duration {duration:g}s exceeds {entry.get('name', template_name)} single-window limit (~{max_s:g}s). Add a clip_plan split or shorten the shot.",
                })

        # Timed gesture/pose advisory on text-prompted models
        if actions and not entry.get("pose_control"):
            has_timed = any(a.get("target_pose") or a.get("repetition") == "once" for a in actions)
            if has_timed:
                warnings.append({
                    "kind": "advisory_timing", "severity": "info", "shot": shot["id"],
                    "message": f"{shot['id']}: {entry.get('name', template_name)} uses text prompting without explicit pose control; exact second-level gesture timings are advisory targets.",
                })

        # Multi-segment camera path check
        if len(camera_track) > 1 and not entry.get("camera_control"):
            warnings.append({
                "kind": "unsupported_camera_control", "severity": "warning", "shot": shot["id"],
                "message": f"{shot['id']}: {len(camera_track)} timed camera segments planned, but {entry.get('name', template_name)} has no explicit camera-path control (prompt-guided fallback only).",
            })

        # End-frame guidance check
        frames_spec = str(entry.get("frames") or "")
        if (shot.get("end_on") or (shot.get("generation") or {}).get("settings", {}).get("image_end")) and "E" not in frames_spec:
            warnings.append({
                "kind": "unsupported_end_frame", "severity": "warning", "shot": shot["id"],
                "message": f"{shot['id']}: end-frame guidance requested, but {entry.get('name', template_name)} does not support ending keyframes.",
            })

        # Audio / speech cue check
        needs_audio = any(cue.get("kind") in ("vocals", "dialogue") for cue in audio_track)
        if needs_audio and not entry.get("audio") and not templates.speaks_its_lines(entry):
            warnings.append({
                "kind": "unsupported_audio_conditioning", "severity": "warning", "shot": shot["id"],
                "message": f"{shot['id']}: vocal/dialogue audio cues planned, but {entry.get('name', template_name)} has neither audio conditioning nor native speech.",
            })
    return warnings


def validate_director_plan(doc: dict[str, Any], catalog: list[dict[str, Any]], *, shot_id: str | None = None) -> dict[str, Any]:
    shots = [s for s in doc.get("shots") or [] if shot_id is None or s["id"] == shot_id]
    timing = [w for s in shots for w in validate_shot_tracks(s)]
    continuity = validate_continuity(doc, shot_id=shot_id)
    capabilities = check_backend_capabilities(doc, catalog, shot_id=shot_id)
    return {"timing": timing, "continuity": continuity, "capabilities": capabilities}


# --------------------------------------------------------------------------------------------------
# Phase 3: Reference Strategy Advisor & Previs Prompt Assembly
# --------------------------------------------------------------------------------------------------

def recommend_references(
    doc: dict[str, Any],
    catalog: list[dict[str, Any]],
    *,
    shot_id: str | None = None,
) -> dict[str, Any]:
    """Deterministic Reference Strategy Advisor (Director Mode Spec Sec 07).
    Evaluates all 7 production situations per shot, lists reusable vs. missing visual assets,
    and recommends which previs slots to generate or reuse without running any GPU work."""
    shots = list(doc.get("shots") or [])
    scenes_by_id = {sc.get("id"): sc for sc in doc.get("scenes") or [] if isinstance(sc, dict)}
    bible = doc.get("bible") or {}
    envs_by_id = {e.get("id"): e for e in bible.get("environments") or [] if isinstance(e, dict)}
    props = [p for p in bible.get("props") or [] if isinstance(p, dict)]
    cast_by_id = {c.get("id"): c for c in doc.get("cast") or [] if isinstance(c, dict)}

    seen_cast: set[str] = set()
    seen_envs: set[str] = set()
    per_shot: list[dict[str, Any]] = []

    for idx, shot in enumerate(shots):
        sid = shot["id"]
        scene = scenes_by_id.get(shot.get("scene_id"))
        start_state = shot.get("start_state") or {}
        end_state = shot.get("end_state") or {}
        env_id = start_state.get("environment_id") or (scene.get("environment_id") if scene else None) or end_state.get("environment_id")
        env = envs_by_id.get(env_id) if env_id else None

        shot_cast_ids: list[str] = []
        for cid in shot.get("cast") or []:
            if cid not in shot_cast_ids:
                shot_cast_ids.append(cid)
        for act in shot.get("actions") or []:
            subj = act.get("subject")
            if subj in cast_by_id and subj not in shot_cast_ids:
                shot_cast_ids.append(subj)
        for st in (start_state, end_state):
            for cid in (st.get("characters") or {}).keys():
                if cid in cast_by_id and cid not in shot_cast_ids:
                    shot_cast_ids.append(cid)

        is_first_cast = [cid for cid in shot_cast_ids if cid not in seen_cast]
        is_first_env = bool(env_id and env_id not in seen_envs)
        seen_cast.update(shot_cast_ids)
        if env_id:
            seen_envs.add(env_id)

        if shot_id is not None and sid != shot_id:
            continue

        reusable: list[dict[str, Any]] = []
        missing: list[dict[str, Any]] = []
        strategies: list[dict[str, Any]] = []
        recommended_slots: list[str] = ["storyboard"]

        def _add_slot(slot: str) -> None:
            if slot not in recommended_slots:
                recommended_slots.append(slot)

        # 1) New / unreferenced character
        missing_chars: list[str] = []
        for cid in shot_cast_ids:
            member = cast_by_id.get(cid)
            if not member:
                continue
            selected = shot.get("cast_photo_pins")
            pins = selected.get(cid) if isinstance(selected, dict) else None
            ref_path = member.get("master") or (member.get("images") or [None])[0]
            if isinstance(pins, list) and pins:
                for path in dict.fromkeys(path for path in pins if isinstance(path, str)):
                    item = {"kind": "cast", "id": cid, "name": member.get("name") or cid, "path": path, "pinned": True}
                    if path in member.get("images", []):
                        reusable.append(item)
                    else:
                        missing.append({**item, "reason": "Pinned photo is no longer on the cast card."})
            elif ref_path:
                reusable.append({"kind": "cast", "id": cid, "name": member.get("name") or cid, "path": ref_path})
            else:
                missing.append({"kind": "cast", "id": cid, "name": member.get("name") or cid, "reason": "No master or reference image yet."})
                if str(member.get("role") or "").lower() != "place":
                    missing_chars.append(member.get("name") or cid)
        if missing_chars or any(cid in is_first_cast and str((cast_by_id.get(cid) or {}).get("role") or "").lower() != "place" for cid in shot_cast_ids):
            has_gap = bool(missing_chars)
            strategies.append({
                "situation": "new_character",
                "recommendation": "character_reference",
                "priority": "high" if has_gap else "info",
                "message": (
                    f"Create/attach character reference(s) for {', '.join(missing_chars)} before shooting."
                    if has_gap else "First appearance of cast member(s): reuse their master character reference(s)."
                ),
            })

        # 2) New / unreferenced environment
        if env is not None:
            env_refs = [r for r in (env.get("references") or []) if r]
            if env_refs:
                reusable.append({"kind": "environment", "id": env["id"], "name": env.get("name") or env["id"], "path": env_refs[0]})
            else:
                missing.append({"kind": "environment", "id": env["id"], "name": env.get("name") or env["id"], "reason": "No environment reference image yet."})
            if not env_refs or is_first_env:
                strategies.append({
                    "situation": "new_environment",
                    "recommendation": "environment_reference",
                    "priority": "high" if not env_refs else "info",
                    "message": (
                        f"Add an environment reference image for {env.get('name') or env['id']} to lock lighting and layout."
                        if not env_refs else f"First shot in {env.get('name') or env['id']}: reuse its environment reference."
                    ),
                })

        # Previs assets already present on this shot
        previs = shot.get("previs") or {}
        for slot in PREVIS_SLOTS:
            entry = previs.get(slot)
            if isinstance(entry, dict) and entry.get("path"):
                reusable.append({"kind": "previs", "id": f"{sid}:{slot}", "name": slot.replace("_", " "), "path": entry["path"]})

        actions = list(shot.get("actions") or [])
        cams = list(shot.get("camera_track") or [])
        clip_plan = list(shot.get("clip_plan") or [])

        # 3) Significant pose change
        start_chars = start_state.get("characters") if isinstance(start_state.get("characters"), dict) else {}
        end_chars = end_state.get("characters") if isinstance(end_state.get("characters"), dict) else {}
        pose_changed = any(
            (start_chars.get(cid) or {}).get("posture")
            and (end_chars.get(cid) or {}).get("posture")
            and (start_chars.get(cid) or {}).get("posture") != (end_chars.get(cid) or {}).get("posture")
            for cid in set(start_chars) & set(end_chars)
        )
        has_target_pose = any(str(a.get("target_pose") or "").strip() for a in actions)
        if has_target_pose or pose_changed:
            _add_slot("start_keyframe")
            _add_slot("end_keyframe")
            strategies.append({
                "situation": "significant_pose_change",
                "recommendation": "pose_or_keyframe",
                "priority": "medium",
                "message": "Shot includes a target pose or posture transition: use start & end keyframes to anchor the pose change.",
            })

        # 4) Continuous motion from previous shot
        prev = shots[idx - 1] if idx > 0 else None
        same_scene_prev = prev is not None and (
            (prev.get("scene_id") == shot.get("scene_id")) if (prev.get("scene_id") or shot.get("scene_id")) else True
        )
        if prev is not None and same_scene_prev and ((shot.get("continuity_mode") or "continuous") == "continuous" or shot.get("continues")):
            _add_slot("start_keyframe")
            prev_end_kf = ((prev.get("previs") or {}).get("end_keyframe") or {}).get("path")
            if prev_end_kf:
                reusable.append({"kind": "previs", "id": f"{prev['id']}:end_keyframe", "name": f"{prev['id']} end keyframe", "path": prev_end_kf})
            strategies.append({
                "situation": "continuous_motion",
                "recommendation": "previous_frame_chaining",
                "priority": "medium",
                "message": f"Continuous with {prev['id']}: chain from {prev['id']}'s ending frame or match a start keyframe.",
            })

        # 5) Precise physical interaction / props
        action_text = " ".join(
            f"{a.get('action') or ''} {a.get('target_pose') or ''} {a.get('notes') or ''}"
            for a in actions
        ) + f" {shot.get('intent') or ''}"
        held_props = any(
            bool((st_char or {}).get("props_held"))
            for st_map in (start_chars, end_chars)
            for st_char in st_map.values()
            if isinstance(st_char, dict)
        )
        shot_props = [p for p in props if p.get("owner_cast_id") in shot_cast_ids]
        for prop in shot_props:
            pref = [r for r in (prop.get("references") or []) if r]
            if pref:
                reusable.append({"kind": "prop", "id": prop["id"], "name": prop.get("name") or prop["id"], "path": pref[0]})
            elif held_props or _INTERACTION_RE.search(action_text):
                missing.append({"kind": "prop", "id": prop["id"], "name": prop.get("name") or prop["id"], "reason": "No prop reference image yet."})
        if held_props or bool(_INTERACTION_RE.search(action_text)):
            _add_slot("start_keyframe")
            _add_slot("end_keyframe")
            strategies.append({
                "situation": "precise_physical_interaction",
                "recommendation": "keyframe_and_prop_reference",
                "priority": "high",
                "message": "Precise object/hand interaction detected: anchor with start/end keyframes and prop reference(s).",
            })

        # 6) Complex choreography (multi-action, multi-subject, or multi-clip)
        acting_subjects = {str(a.get("subject") or "").strip() for a in actions if str(a.get("subject") or "").strip()}
        if len(actions) >= 2 or len(clip_plan) >= 2 or len(acting_subjects) >= 2:
            _add_slot("start_keyframe")
            _add_slot("end_keyframe")
            strategies.append({
                "situation": "complex_choreography",
                "recommendation": "multi_keyframe_anchor",
                "priority": "high",
                "message": "Multi-beat or multi-subject choreography: generate storyboard plus start & end keyframes.",
            })

        # 7) Simple camera movement (no pose/interaction/choreography complexity)
        if not any(s["situation"] in ("significant_pose_change", "precise_physical_interaction", "complex_choreography") for s in strategies):
            has_cam = bool(cams or str(shot.get("camera") or "").strip())
            if has_cam or len(actions) <= 1:
                strategies.append({
                    "situation": "simple_camera_movement",
                    "recommendation": "storyboard_only",
                    "priority": "low",
                    "message": "Simple camera/action shot: rough storyboard + prompt guidance is sufficient (skip extra keyframes).",
                })

        # Missing recommended previs slots
        for slot in recommended_slots:
            if not (isinstance(previs.get(slot), dict) and previs[slot].get("path")):
                missing.append({"kind": "previs", "id": f"{sid}:{slot}", "name": slot.replace("_", " "), "slot": slot, "reason": f"Recommended {slot.replace('_', ' ')} not generated yet."})

        # Honest backend end-frame capability hint
        template_name = (shot.get("generation") or {}).get("template") or "gen_video"
        entry = templates.resolve(catalog, template_name) if catalog else None
        supports_end_frame = ("E" in str(entry.get("frames") or "")) if entry is not None else None
        if "end_keyframe" in recommended_slots and supports_end_frame is False:
            strategies.append({
                "situation": "backend_end_frame_limit",
                "recommendation": "advisory",
                "priority": "info",
                "message": f"Selected video template ({entry.get('name', template_name)}) has no end-frame input; end keyframe will still guide animatic/planning.",
            })

        per_shot.append({
            "shot": sid,
            "recommended_slots": recommended_slots,
            "supports_end_frame": supports_end_frame,
            "strategies": strategies,
            "reusable_assets": reusable,
            "missing_assets": missing,
        })

    return {"shots": per_shot}


def build_previs_prompt(doc: dict[str, Any], shot: dict[str, Any], *, slot: str = "storyboard") -> str:
    """Build a concise image-generation prompt for a shot's rough storyboard or start/end keyframe."""
    if slot not in PREVIS_SLOTS:
        raise model.OperationError(f"slot must be one of {', '.join(PREVIS_SLOTS)}, got {slot!r}.")
    brief = doc.get("brief") or {}
    style_obj = doc.get("style") or {}
    scenes_by_id = {sc.get("id"): sc for sc in doc.get("scenes") or [] if isinstance(sc, dict)}
    envs_by_id = {e.get("id"): e for e in (doc.get("bible") or {}).get("environments") or [] if isinstance(e, dict)}
    cast_by_id = {c.get("id"): c for c in doc.get("cast") or [] if isinstance(c, dict)}

    scene = scenes_by_id.get(shot.get("scene_id"))
    state = (shot.get("end_state") or {}) if slot == "end_keyframe" else (shot.get("start_state") or {})
    env_id = state.get("environment_id") or (scene.get("environment_id") if scene else None)
    env = envs_by_id.get(env_id) if env_id else None

    previs = shot.get("previs") or {}
    has_start_kf = bool(isinstance(previs.get("start_keyframe"), dict) and previs["start_keyframe"].get("path"))
    has_end_kf = bool(isinstance(previs.get("end_keyframe"), dict) and previs["end_keyframe"].get("path"))

    parts: list[str] = []
    if slot == "storyboard":
        if has_start_kf:
            parts.append("Mid-action storyboard frame edited directly from the start keyframe, preserving its exact camera framing, lighting, background, and cast")
        elif has_end_kf:
            parts.append("Mid-action storyboard frame edited directly from the end keyframe, preserving its exact camera framing, lighting, background, and cast")
        else:
            parts.append("Rough cinematic storyboard frame, clear visual blocking and framing")
    elif slot == "start_keyframe":
        parts.append("Photorealistic cinematic film still for the opening frame, natural single-camera framing, grounded stance with real contact shadows and matched scene lighting")
    else:
        if has_start_kf:
            parts.append("Photorealistic cinematic film still for the final frame of this exact shot, preserving the start keyframe's camera lens, perspective, background setting, ambient/rim lighting, and grounded physics while naturally completing the closing pose and action")
        else:
            parts.append("Photorealistic cinematic film still for the final frame, natural single-camera framing, grounded stance with real contact shadows and matched scene lighting")

    style_bits = [*(brief.get("style_tags") or []), str(brief.get("style") or ""), str(style_obj.get("look") or "")]
    style_str = ", ".join(s.strip() for s in style_bits if str(s or "").strip())
    if style_str:
        parts.append(f"Style: {style_str}")

    if env:
        env_desc = ", ".join(x for x in (env.get("name"), env.get("description"), env.get("layout")) if str(x or "").strip())
        if env_desc:
            parts.append(f"Setting: {env_desc}")
    atmo = ", ".join(
        x for x in (
            state.get("lighting") or (scene.get("lighting") if scene else None) or (env.get("lighting") if env else None),
            state.get("weather") or (scene.get("weather") if scene else None) or (env.get("weather") if env else None),
            (scene.get("time_of_day") if scene else None) or (env.get("time_of_day") if env else None),
        ) if str(x or "").strip()
    )
    if atmo:
        parts.append(f"Atmosphere: {atmo}")

    # Camera framing
    cams = sorted(shot.get("camera_track") or [], key=lambda c: float(c.get("start_s", 0)))
    cam_seg = (cams[-1] if slot == "end_keyframe" else cams[0]) if cams else None
    if cam_seg:
        cam_str = " ".join(x for x in (cam_seg.get("framing"), cam_seg.get("movement"), cam_seg.get("notes")) if str(x or "").strip())
        if cam_str:
            parts.append(f"Camera: {cam_str}")
    elif str(shot.get("camera") or "").strip():
        parts.append(f"Camera: {shot['camera']}")

    # Subject / cast & state
    chars_state = state.get("characters") if isinstance(state.get("characters"), dict) else {}
    cast_lines: list[str] = []
    for cid in shot.get("cast") or []:
        member = cast_by_id.get(cid)
        name = (member.get("name") if member else None) or cid
        desc = (member.get("description") if member else "") or ""
        cstate = chars_state.get(cid) if isinstance(chars_state.get(cid), dict) else {}
        details = [x for x in (desc[:120], cstate.get("wardrobe"), cstate.get("posture"), cstate.get("expression"), cstate.get("location")) if str(x or "").strip()]
        cast_lines.append(f"{name} ({', '.join(details)})" if details else name)
    if cast_lines:
        parts.append("Subjects: " + "; ".join(cast_lines))

    # Action / intent
    actions = sorted(shot.get("actions") or [], key=lambda a: float(a.get("start_s", 0)))
    if actions:
        chosen = actions[-1] if slot == "end_keyframe" else actions[0]
        act_bits = [chosen.get("action"), f"target pose: {chosen['target_pose']}" if chosen.get("target_pose") else ""]
        act_str = ", ".join(x for x in act_bits if str(x or "").strip())
        if act_str:
            parts.append(f"Beat: {act_str}")
    if str(shot.get("intent") or "").strip():
        parts.append(str(shot["intent"]).strip())
    elif str(shot.get("title") or "").strip():
        parts.append(str(shot["title"]).strip())

    return ". ".join(parts).strip() + "."


# --------------------------------------------------------------------------------------------------
# Autonomy Policy, Approval Checks, and Proposal Diff Computation
# --------------------------------------------------------------------------------------------------

def _targets_approved_item(doc: dict[str, Any], ops: list[dict[str, Any]]) -> bool:
    for op in ops:
        name = op.get("op")
        if name in ("bible_upsert", "bible_remove"):
            domain = op.get("domain")
            item_id = op.get("id") or (op.get("item") or {}).get("id")
            if domain in BIBLE_DOMAINS and item_id:
                existing = next((x for x in (doc.get("bible") or {}).get(domain, []) if x.get("id") == item_id), None)
                if existing and existing.get("approved"):
                    return True
        elif name in ("scene_upsert", "scene_remove"):
            sid = op.get("id") or (op.get("scene") or {}).get("id")
            if sid:
                existing = next((s for s in doc.get("scenes") or [] if s.get("id") == sid), None)
                if existing and existing.get("approved"):
                    return True
                if name == "scene_remove" and any(sh.get("scene_id") == sid and sh.get("approved") for sh in doc.get("shots") or []):
                    return True
            if name == "scene_upsert":
                scene_payload = op.get("scene") or {}
                shot_ids = scene_payload.get("shot_ids") if isinstance(scene_payload.get("shot_ids"), list) else scene_payload.get("shots")
                if isinstance(shot_ids, list) and any(sh["id"] in shot_ids and sh.get("approved") for sh in doc.get("shots") or []):
                    return True
        elif name == "shot_tracks":
            shot = next((s for s in doc.get("shots") or [] if s.get("id") == op.get("shot")), None)
            if shot is None:
                continue
            if shot.get("approved"):
                return True
            for track_key in TRACK_KEYS:
                incoming = op.get(track_key)
                if not isinstance(incoming, list):
                    continue
                existing_by_id = {b.get("id"): b for b in shot.get(track_key) or [] if isinstance(b, dict)}
                incoming_ids = {b.get("id") for b in incoming if isinstance(b, dict) and b.get("id")}
                for bid, old in existing_by_id.items():
                    if not old.get("approved"):
                        continue
                    if bid not in incoming_ids:
                        return True
                    new = next((b for b in incoming if isinstance(b, dict) and b.get("id") == bid), None)
                    if new is not None and new != old:
                        return True
        elif name == "shot_previs":
            shot = next((s for s in doc.get("shots") or [] if s.get("id") == op.get("shot")), None)
            if shot is None:
                continue
            if shot.get("approved"):
                return True
            slot = op.get("slot")
            if slot in PREVIS_SLOTS:
                existing_slot = (shot.get("previs") or {}).get(slot)
                if isinstance(existing_slot, dict) and existing_slot.get("approved"):
                    return True
    return False


def requires_approval(doc: dict[str, Any], ops: list[dict[str, Any]], *, category: str = "shot_composition", by: str = "deepy") -> bool:
    if by == "user":
        return False
    autonomy = (doc.get("director") or {}).get("autonomy") or "collaborative"
    policy = AUTONOMY_POLICY.get(category, AUTONOMY_POLICY["shot_composition"])
    if policy.get(autonomy, "user") == "user":
        return True
    return _targets_approved_item(doc, ops)


def compute_diff(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute concise before/after field diffs across bible, scenes, and shots."""
    diffs: list[dict[str, Any]] = []

    def diff_list(entity_label: str, before_items: list[dict[str, Any]], after_items: list[dict[str, Any]], prefix: str) -> None:
        bmap = {item["id"]: item for item in before_items if isinstance(item, dict) and item.get("id")}
        amap = {item["id"]: item for item in after_items if isinstance(item, dict) and item.get("id")}
        for eid in sorted(set(bmap) | set(amap)):
            bval, aval = bmap.get(eid), amap.get(eid)
            if bval is None:
                diffs.append({"path": f"{prefix}.{eid}", "entity": entity_label, "field": "created", "before": None, "after": aval})
            elif aval is None:
                diffs.append({"path": f"{prefix}.{eid}", "entity": entity_label, "field": "removed", "before": bval, "after": None})
            else:
                for key in sorted(set(bval) | set(aval)):
                    if key in ("updated_rev", "updated_by"):
                        continue
                    if bval.get(key) != aval.get(key):
                        diffs.append({"path": f"{prefix}.{eid}.{key}", "entity": f"{entity_label}:{eid}", "field": key, "before": bval.get(key), "after": aval.get(key)})

    for domain in BIBLE_DOMAINS:
        diff_list(domain, (before.get("bible") or {}).get(domain, []), (after.get("bible") or {}).get(domain, []), f"bible.{domain}")
    diff_list("scene", before.get("scenes") or [], after.get("scenes") or [], "scenes")
    diff_list("shot", before.get("shots") or [], after.get("shots") or [], "shots")
    return diffs


def preview_ops(doc: dict[str, Any], ops: list[dict[str, Any]], *, by: str = "deepy", base_revision: int | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Simulate ops on a deep copy of doc (validating locks and timing upfront) and return (after_doc, diffs)."""
    simulated = copy.deepcopy(doc)
    model.apply_ops(simulated, ops, by=by, base_revision=base_revision)
    return simulated, compute_diff(doc, simulated)


# --------------------------------------------------------------------------------------------------
# Scoped LLM Context Assembly
# --------------------------------------------------------------------------------------------------

def build_scoped_context(
    doc: dict[str, Any],
    catalog: list[dict[str, Any]],
    *,
    scope: str = "project",
    scene_id: str | None = None,
    shot_id: str | None = None,
    beat_id: str | None = None,
) -> dict[str, Any]:
    """Assemble only the relevant production facts for the requested scope."""
    bible = doc.get("bible") or {}
    scenes = doc.get("scenes") or []
    shots = doc.get("shots") or []
    cast_by_id = {m["id"]: m for m in doc.get("cast") or []}
    env_by_id = {e["id"]: e for e in bible.get("environments") or []}
    props = bible.get("props") or []
    rules = bible.get("continuity_rules") or []

    selected_shot = next((s for s in shots if s["id"] == shot_id), None) if shot_id else None
    if selected_shot is not None and not scene_id:
        scene_id = selected_shot.get("scene_id")
    selected_scene = next((sc for sc in scenes if sc["id"] == scene_id), None) if scene_id else None

    if selected_shot is not None:
        scope_shots = [selected_shot]
    elif selected_scene is not None:
        scope_shots = [s for s in shots if s.get("scene_id") == selected_scene["id"]]
    else:
        scope_shots = shots

    # Referenced entities only
    ref_cast_ids: set[str] = set()
    ref_env_ids: set[str] = set()
    if selected_scene and selected_scene.get("environment_id"):
        ref_env_ids.add(selected_scene["environment_id"])
    for s in scope_shots:
        ref_cast_ids.update(s.get("cast") or [])
        for a in s.get("actions") or []:
            if a.get("subject") in cast_by_id:
                ref_cast_ids.add(a["subject"])
        for st in (s.get("start_state") or {}, s.get("end_state") or {}):
            if st.get("environment_id"):
                ref_env_ids.add(st["environment_id"])
            ref_cast_ids.update((st.get("characters") or {}).keys())

    relevant_cast = [{"id": cid, "name": cast_by_id[cid].get("name"), "role": cast_by_id[cid].get("role"),
                      "description": cast_by_id[cid].get("description"), "locked": cast_by_id[cid].get("locked")}
                     for cid in sorted(ref_cast_ids) if cid in cast_by_id]
    relevant_envs = [env_by_id[eid] for eid in sorted(ref_env_ids) if eid in env_by_id]
    relevant_props = [p for p in props if not ref_cast_ids or p.get("owner_cast_id") in (None, "", *ref_cast_ids)]
    relevant_rules = [r for r in rules if not r.get("subject_id") or r.get("subject_id") in ref_cast_ids or r.get("subject_id") in ref_env_ids]

    payload: dict[str, Any] = {
        "production": doc.get("id"),
        "revision": doc.get("revision"),
        "autonomy": (doc.get("director") or {}).get("autonomy", "collaborative"),
        "scope": {"level": scope, "scene_id": scene_id, "shot_id": shot_id, "beat_id": beat_id},
        "style": doc.get("style") or {},
        "bible": {"cast": relevant_cast, "environments": relevant_envs, "props": relevant_props, "continuity_rules": relevant_rules},
        "pending_proposals": [{"id": p["id"], "summary": p.get("summary"), "scope": p.get("scope"), "diff_count": len(p.get("diffs") or [])}
                              for p in doc.get("proposals") or [] if p.get("status") == "pending"],
    }

    if selected_scene is not None:
        payload["scene"] = selected_scene
    if selected_shot is not None:
        payload["shot"] = {
            k: selected_shot.get(k) for k in (
                "id", "title", "scene_id", "duration_s", "intent", "camera", "cast", "locked", "approved",
                "continuity_mode", "intentional_changes", "start_state", "end_state", "clip_plan",
                "actions", "camera_track", "expression_track", "audio_track", "previs",
            )
        }
        if beat_id:
            for tk in TRACK_KEYS:
                found = next((b for b in selected_shot.get(tk) or [] if b.get("id") == beat_id), None)
                if found is not None:
                    payload["selected_beat"] = {"track": tk, "beat": found}
                    break
        idx = next((i for i, s in enumerate(shots) if s["id"] == selected_shot["id"]), -1)
        if idx > 0:
            payload["prev_shot"] = {"id": shots[idx - 1]["id"], "scene_id": shots[idx - 1].get("scene_id"), "end_state": shots[idx - 1].get("end_state") or {}}
        if 0 <= idx < len(shots) - 1:
            payload["next_shot"] = {"id": shots[idx + 1]["id"], "scene_id": shots[idx + 1].get("scene_id"), "start_state": shots[idx + 1].get("start_state") or {}}
        payload["validation"] = validate_director_plan(doc, catalog, shot_id=selected_shot["id"])
        rec = recommend_references(doc, catalog, shot_id=selected_shot["id"])["shots"]
        if rec:
            payload["references"] = rec[0]
    else:
        payload["scenes"] = scenes if selected_scene is None else [selected_scene]
        payload["shots"] = [{"id": s["id"], "title": s.get("title"), "scene_id": s.get("scene_id"), "duration_s": s.get("duration_s"),
                             "locked": s.get("locked"), "approved": s.get("approved"), "action_count": len(s.get("actions") or []),
                             "previs_slots": [slot for slot in PREVIS_SLOTS if isinstance((s.get("previs") or {}).get(slot), dict) and (s.get("previs") or {})[slot].get("path")]}
                            for s in scope_shots]
        payload["validation"] = validate_director_plan(doc, catalog)
        scope_ids = {s["id"] for s in scope_shots}
        payload["references"] = [
            {"shot": r["shot"], "recommended_slots": r["recommended_slots"], "missing_count": len(r["missing_assets"])}
            for r in recommend_references(doc, catalog)["shots"]
            if r["shot"] in scope_ids
        ]
    return payload


# --------------------------------------------------------------------------------------------------
# Production.apply() Operation Handlers
# --------------------------------------------------------------------------------------------------

def _op_director_autonomy(doc, op, by, revision, base_revision):
    if by != "user":
        raise model.OperationError("Only the user can change the Director Mode autonomy level.")
    mode = str(op.get("autonomy") or "").strip().lower()
    if mode not in AUTONOMY_MODES:
        raise model.OperationError(f"autonomy must be one of {', '.join(AUTONOMY_MODES)}, got {mode!r}.")
    doc.setdefault("director", {})["autonomy"] = mode
    return {"autonomy": mode}


def _label_from_slug_id(item_id: str | None, prefixes: tuple[str, ...]) -> str:
    text = str(item_id or "").strip()
    if not text or re.fullmatch(r"(?:e|p|r|sc)\d+", text, re.IGNORECASE):
        return ""
    lower = text.casefold()
    for prefix in prefixes:
        if lower.startswith(prefix):
            text = text[len(prefix):]
            break
    words = [part for part in re.split(r"[_\-\s]+", text) if part]
    return " ".join(w.capitalize() for w in words)


def _op_bible_upsert(doc, op, by, revision, base_revision):
    domain = op.get("domain")
    if domain not in BIBLE_DOMAINS:
        raise model.OperationError(f"Unknown bible domain {domain!r}. Known: {', '.join(BIBLE_DOMAINS)}.")
    item = copy.deepcopy(dict(op.get("item") or {}))
    if domain in ("environments", "props"):
        if not str(item.get("name") or "").strip() and str(item.get("title") or "").strip():
            item["name"] = str(item.pop("title")).strip()
        else:
            item.pop("title", None)
    if domain == "props":
        for alias in ("subject_id", "owner", "cast_id"):
            if alias in item:
                alias_val = item.pop(alias)
                if not item.get("owner_cast_id") and alias_val:
                    item["owner_cast_id"] = model.cast_ids(doc, [alias_val])[0] if isinstance(alias_val, str) else alias_val
    items = doc.setdefault("bible", {}).setdefault(domain, [])
    item_id = op.get("id") or item.get("id")
    existing = next((x for x in items if x.get("id") == item_id), None) if item_id else None
    if existing is not None:
        if by != "user" and existing.get("locked"):
            raise model.OperationError(f"Bible {domain} item {existing['id']} is locked by the user.")
        if by != "user":
            item.pop("locked", None)
            item.pop("approved", None)
        mutating_content = any(k not in ("locked", "approved") and item.get(k) != existing.get(k) for k in item)
        existing.update(item)
        if mutating_content and "approved" not in item:
            existing["approved"] = False
        normalize_director_fields(doc)
        return {"id": existing["id"], "domain": domain}
    item["id"] = item_id or _next_prefixed_id(BIBLE_PREFIXES[domain], items)
    if domain in ("environments", "props") and not str(item.get("name") or "").strip():
        derived = _label_from_slug_id(item["id"], ("env_", "env-", "environment_", "prop_", "prop-"))
        if derived:
            item["name"] = derived
    if by != "user":
        item["locked"] = False
        item["approved"] = False
    items.append(item)
    normalize_director_fields(doc)
    return {"id": item["id"], "domain": domain}


def _op_bible_remove(doc, op, by, revision, base_revision):
    domain = op.get("domain")
    if domain not in BIBLE_DOMAINS:
        raise model.OperationError(f"Unknown bible domain {domain!r}. Known: {', '.join(BIBLE_DOMAINS)}.")
    items = doc.setdefault("bible", {}).setdefault(domain, [])
    existing = model.find(items, op.get("id"), f"bible {domain} item")
    if by != "user" and existing.get("locked"):
        raise model.OperationError(f"Bible {domain} item {existing['id']} is locked by the user.")
    items.remove(existing)
    return {"removed": existing["id"], "domain": domain}


def split_shot_tracks(first: dict[str, Any], second: dict[str, Any], at_s: float, *, by: str = "user") -> None:
    """Split and rebase timed tracks, clip_plan, previs slots, and continuity states when a shot is split at `at_s`."""
    split_at = round(float(at_s), 3)
    if by != "user":
        for track_key in TRACK_KEYS:
            for item in first.get(track_key) or []:
                if isinstance(item, dict) and item.get("locked") and float(item.get("end_s") or 0.0) > split_at + 1e-6:
                    raise model.OperationError(
                        f"Shot {first['id']}: cannot split at {split_at:g}s because locked {track_key} beat {item.get('id')} extends past the split point."
                    )
        end_kf = (first.get("previs") or {}).get("end_keyframe")
        if isinstance(end_kf, dict) and end_kf.get("locked"):
            raise model.OperationError(
                f"Shot {first['id']}: cannot split because previs end_keyframe is locked by the user."
            )
    for track_key in TRACK_KEYS:
        first_items: list[dict[str, Any]] = []
        second_items: list[dict[str, Any]] = []
        prefix = TRACK_PREFIXES[track_key]
        for raw in first.get(track_key) or []:
            if not isinstance(raw, dict):
                continue
            item = copy.deepcopy(raw)
            start_s = float(item.get("start_s") or 0.0)
            end_s = float(item.get("end_s") or 0.0)
            if end_s <= split_at + 1e-6:
                item["end_s"] = round(min(end_s, split_at), 3)
                first_items.append(item)
            elif start_s >= split_at - 1e-6:
                item["start_s"] = round(max(0.0, start_s - split_at), 3)
                item["end_s"] = round(max(item["start_s"], end_s - split_at), 3)
                second_items.append(item)
            else:
                left = copy.deepcopy(item)
                left["end_s"] = split_at
                first_items.append(left)
                right = copy.deepcopy(item)
                right["id"] = _next_prefixed_id(prefix, [*(first.get(track_key) or []), *second_items])
                right["start_s"] = 0.0
                right["end_s"] = round(end_s - split_at, 3)
                second_items.append(right)
        first[track_key] = first_items
        second[track_key] = second_items

    clips_first: list[dict[str, Any]] = []
    clips_second: list[dict[str, Any]] = []
    for raw in first.get("clip_plan") or []:
        if not isinstance(raw, dict):
            continue
        clip = copy.deepcopy(raw)
        cs = float(clip.get("start_s") or 0.0)
        ce = float(clip.get("end_s") or 0.0)
        if ce <= split_at + 1e-6:
            clip["end_s"] = round(min(ce, split_at), 3)
            clip["duration_s"] = round(max(0.0, clip["end_s"] - cs), 3)
            clips_first.append(clip)
        elif cs >= split_at - 1e-6:
            ns = round(max(0.0, cs - split_at), 3)
            ne = round(max(ns, ce - split_at), 3)
            clip["start_s"], clip["end_s"], clip["duration_s"] = ns, ne, round(ne - ns, 3)
            clips_second.append(clip)
        else:
            left = copy.deepcopy(clip)
            left["end_s"], left["duration_s"] = split_at, round(split_at - cs, 3)
            clips_first.append(left)
            right = copy.deepcopy(clip)
            ne = round(ce - split_at, 3)
            right["start_s"], right["end_s"], right["duration_s"] = 0.0, ne, ne
            clips_second.append(right)
    for idx, clip in enumerate(clips_first, 1):
        clip["index"] = idx
    for idx, clip in enumerate(clips_second, 1):
        clip["index"] = idx
    first["clip_plan"] = clips_first
    second["clip_plan"] = clips_second

    second["scene_id"] = first.get("scene_id")
    second["continuity_mode"] = "continuous"
    second["end_state"] = copy.deepcopy(first.get("end_state") or {})
    first["end_state"] = {}
    first_previs = copy.deepcopy(first.get("previs") or {})
    second["previs"] = {
        "storyboard": None,
        "start_keyframe": None,
        "end_keyframe": copy.deepcopy(first_previs.get("end_keyframe")),
        "notes": "",
    }
    first_previs["end_keyframe"] = None
    first["previs"] = first_previs
    normalize_director_shot(first)
    normalize_director_shot(second)


def _op_scene_upsert(doc, op, by, revision, base_revision):
    fields = copy.deepcopy(dict(op.get("scene") or {}))
    # Normalize common LLM field aliases (name -> title, shots -> shot_ids, intent/description -> summary, environment/location -> environment_id).
    if "name" in fields:
        alias_name = fields.pop("name")
        if not str(fields.get("title") or "").strip() and str(alias_name or "").strip():
            fields["title"] = str(alias_name).strip()
    for alias in ("intent", "description"):
        if alias in fields:
            alias_val = fields.pop(alias)
            if not str(fields.get("summary") or "").strip() and str(alias_val or "").strip():
                fields["summary"] = str(alias_val).strip()
    for alias in ("environment", "location"):
        if alias in fields:
            alias_env = fields.pop(alias)
            if not fields.get("environment_id") and isinstance(alias_env, str) and alias_env.strip():
                envs = (doc.get("bible") or {}).get("environments") or []
                matched = next((e["id"] for e in envs if e.get("id") == alias_env.strip() or str(e.get("name") or "").casefold() == alias_env.strip().casefold()), None)
                fields["environment_id"] = matched or alias_env.strip()
    scenes = doc.setdefault("scenes", [])
    scene_id = op.get("id") or fields.get("id")
    existing = next((s for s in scenes if s.get("id") == scene_id), None) if scene_id else None
    shot_ids = fields.pop("shot_ids", None)
    alias_shots = fields.pop("shots", None)
    if shot_ids is None and isinstance(alias_shots, list):
        shot_ids = alias_shots
    if existing is not None and by != "user" and existing.get("locked"):
        raise model.OperationError(f"Scene {existing['id']} is locked by the user.")
    target_id = existing["id"] if existing is not None else (scene_id or _next_prefixed_id("sc", scenes))
    if isinstance(shot_ids, list) and by != "user":
        scenes_by_id = {sc.get("id"): sc for sc in scenes if isinstance(sc, dict)}
        for shot in doc.get("shots") or []:
            if shot["id"] in shot_ids:
                if shot.get("locked"):
                    raise model.OperationError(f"Shot {shot['id']} is locked by the user.")
                old_scene = scenes_by_id.get(shot.get("scene_id"))
                if old_scene is not None and old_scene.get("id") != target_id and old_scene.get("locked"):
                    raise model.OperationError(f"Shot {shot['id']} belongs to locked scene {old_scene['id']}.")
    if existing is not None:
        if by != "user":
            fields.pop("locked", None)
            fields.pop("approved", None)
        mutating_content = any(k not in ("locked", "approved") and fields.get(k) != existing.get(k) for k in fields)
        existing.update(fields)
        if mutating_content and "approved" not in fields:
            existing["approved"] = False
    else:
        fields["id"] = target_id
        if by != "user":
            fields["locked"] = False
            fields["approved"] = False
        scenes.append(fields)
    if isinstance(shot_ids, list):
        for shot in doc.get("shots") or []:
            if shot["id"] in shot_ids:
                shot["scene_id"] = target_id
                if existing and existing.get("title"):
                    shot["section"] = existing["title"]
                elif fields.get("title"):
                    shot["section"] = fields["title"]
    normalize_director_fields(doc)
    return {"id": target_id}


def _op_scene_remove(doc, op, by, revision, base_revision):
    scenes = doc.setdefault("scenes", [])
    existing = model.find(scenes, op.get("id"), "scene")
    if by != "user" and existing.get("locked"):
        raise model.OperationError(f"Scene {existing['id']} is locked by the user.")
    if by != "user":
        locked_shots = [shot["id"] for shot in doc.get("shots") or [] if shot.get("scene_id") == existing["id"] and shot.get("locked")]
        if locked_shots:
            raise model.OperationError(f"Scene {existing['id']} contains locked shot(s) ({', '.join(locked_shots)}) and cannot be removed.")
    scenes.remove(existing)
    for shot in doc.get("shots") or []:
        if shot.get("scene_id") == existing["id"]:
            shot["scene_id"] = None
    return {"removed": existing["id"]}


def _normalize_track_item(track_key: str, item: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(item)
    out.setdefault("locked", False)
    out.setdefault("approved", False)
    if track_key == "actions":
        out.setdefault("subject", "")
        out.setdefault("action", "")
        out.setdefault("target_pose", "")
        if out.get("repetition") not in REPETITION_MODES:
            out["repetition"] = "once"
        out.setdefault("notes", "")
    elif track_key == "camera_track":
        out.setdefault("framing", "")
        out.setdefault("movement", "")
        out.setdefault("notes", "")
    elif track_key == "expression_track":
        out.setdefault("subject", "")
        out.setdefault("expression", "")
    elif track_key == "audio_track":
        if out.get("kind") not in AUDIO_CUE_KINDS:
            out["kind"] = "music"
        out.setdefault("text", "")
        out.setdefault("timing_locked", False)
        out.setdefault("uncertain", False)
    return out


def _beat_content_equal(track_key: str, a: dict[str, Any], b: dict[str, Any]) -> bool:
    na = _normalize_track_item(track_key, a)
    nb = _normalize_track_item(track_key, b)
    for k in ("approved", "locked"):
        na.pop(k, None)
        nb.pop(k, None)
    return na == nb


def _check_track_locks(shot: dict[str, Any], track_key: str, incoming: list[dict[str, Any]], by: str) -> None:
    if by == "user":
        return
    old_by_id = {b.get("id"): b for b in shot.get(track_key) or [] if isinstance(b, dict) and b.get("id")}
    new_by_id = {b.get("id"): b for b in incoming if isinstance(b, dict) and b.get("id")}
    for bid, old in old_by_id.items():
        if not old.get("locked"):
            continue
        if bid not in new_by_id:
            raise model.OperationError(f"Shot {shot['id']}: {track_key} beat {bid} is locked by the user.")
        if not _beat_content_equal(track_key, new_by_id[bid], old):
            raise model.OperationError(f"Shot {shot['id']}: {track_key} beat {bid} is locked by the user.")


def _op_shot_tracks(doc, op, by, revision, base_revision):
    shot = model.find(doc["shots"], op.get("shot"), "shot")
    scene = next((sc for sc in doc.get("scenes") or [] if sc.get("id") == shot.get("scene_id")), None)
    if by != "user" and (shot.get("locked") or (scene and scene.get("locked"))):
        raise model.OperationError(f"Shot {shot['id']} is locked by the user.")
    if by != "user" and (rev := op.get("revision", base_revision)) is not None and shot.get("updated_by") == "user" and shot.get("updated_rev", 0) > rev:
        raise model.OperationError(f"The user changed shot {shot['id']} since revision {rev}. Read it again before editing.", current=copy.deepcopy(shot))

    changed: list[str] = []
    content_changed = False

    # Optional scalar/state fields
    for key in ("scene_id", "continuity_mode", "start_state", "end_state", "intentional_changes", "clip_plan"):
        if key not in op:
            continue
        val = copy.deepcopy(op[key])
        if key == "continuity_mode" and val not in CONTINUITY_MODES:
            raise model.OperationError(f"continuity_mode must be one of {', '.join(CONTINUITY_MODES)}, got {val!r}.")
        if key == "scene_id" and val is not None:
            sc = model.find(doc.get("scenes") or [], val, "scene")
            if by != "user" and sc.get("locked"):
                raise model.OperationError(f"Scene {val} is locked by the user.")
        if shot.get(key) != val:
            shot[key] = val
            changed.append(key)
            content_changed = True

    # Timecoded tracks (only supplied tracks are modified; untouched tracks remain preserved)
    for track_key in TRACK_KEYS:
        if track_key not in op:
            continue
        incoming = copy.deepcopy(op[track_key])
        if not isinstance(incoming, list):
            raise model.OperationError(f"Shot {shot['id']}: {track_key} must be a list.")
        # Assign IDs to new beats before validation
        prefix = TRACK_PREFIXES[track_key]
        existing_by_id = {b.get("id"): b for b in shot.get(track_key) or [] if isinstance(b, dict) and b.get("id")}
        for item in incoming:
            if isinstance(item, dict) and not item.get("id"):
                item["id"] = _next_prefixed_id(prefix, [*list(existing_by_id.values()), *incoming])
        _check_track_locks(shot, track_key, incoming, by)
        validate_track_items(shot, track_key, incoming)
        # Preserve per-beat approval on untouched beats; reset approval only on modified/new beats (unless user explicitly sets approved)
        for item in incoming:
            old = existing_by_id.get(item.get("id"))
            same_content = old is not None and _beat_content_equal(track_key, item, old)
            if by != "user":
                item["locked"] = old.get("locked", False) if old else False
                item["approved"] = old.get("approved", False) if same_content else False
            else:
                if old is not None and "locked" not in item:
                    item["locked"] = old.get("locked", False)
                if old is not None and "approved" not in item:
                    item["approved"] = old.get("approved", False) if same_content else False
        if shot.get(track_key) != incoming:
            shot[track_key] = incoming
            changed.append(track_key)
            content_changed = True

    # Explicit approval toggle (user only)
    if "approved" in op:
        if by != "user":
            raise model.OperationError("Only the user can approve shots.")
        shot["approved"] = bool(op["approved"])
        changed.append("approved")
    elif content_changed:
        # Scoped invalidation: reset shot approval only for this modified shot
        shot["approved"] = False

    if changed:
        shot["updated_by"], shot["updated_rev"] = by, revision
    normalize_director_shot(shot)
    return {"shot": shot["id"], "changed": changed, "warnings": validate_shot_tracks(shot)}


def _op_proposal_stage(doc, op, by, revision, base_revision):
    proposed_ops = copy.deepcopy(list(op.get("ops") or []))
    if not proposed_ops:
        raise model.OperationError("A proposal must include at least one operation.")
    # Freeze dynamic timestamps on staged shot_previs ops so acceptance diff checks stay deterministic
    staged_now = model.now()
    for sub in proposed_ops:
        if isinstance(sub, dict) and sub.get("op") == "shot_previs" and ("path" in sub or isinstance(sub.get("item"), dict)):
            item = sub.get("item")
            if "created" not in sub and not (isinstance(item, dict) and "created" in item):
                sub["created"] = staged_now
    # Validate proposed ops against current doc before staging (catches locked items & invalid times immediately)
    _, diffs = preview_ops(doc, proposed_ops, by=by, base_revision=op.get("base_revision", base_revision))
    proposals = doc.setdefault("proposals", [])
    record = {
        "id": _next_prefixed_id("pr", proposals),
        "created": model.now(),
        "by": by,
        "scope": copy.deepcopy(op.get("scope") or {"level": "project"}),
        "summary": str(op.get("summary") or "").strip(),
        "category": str(op.get("category") or "shot_composition"),
        "base_revision": doc.get("revision", 0),
        "ops": proposed_ops,
        "diffs": diffs,
        "status": "pending",
    }
    proposals.append(record)
    return {"proposal": record["id"], "diffs": diffs}


def _op_proposal_accept(doc, op, by, revision, base_revision):
    if by != "user":
        raise model.OperationError("Only the user can accept a staged proposal.")
    proposals = doc.setdefault("proposals", [])
    prop = model.find(proposals, op.get("proposal"), "proposal")
    if prop.get("status") != "pending":
        raise model.OperationError(f"Proposal {prop['id']} is already {prop.get('status')}.")
    original_by = prop.get("by") or "deepy"
    proposed_ops = copy.deepcopy(list(prop.get("ops") or []))
    # Revalidate locks as original actor and verify affected fields still match the reviewed diff
    _, current_diffs = preview_ops(doc, proposed_ops, by=original_by, base_revision=None)
    if current_diffs != (prop.get("diffs") or []):
        raise model.OperationError(
            f"Proposal {prop['id']} is stale because affected items changed since it was staged; reject it and re-propose against the current plan."
        )
    results = []
    for sub in proposed_ops:
        handler = model._OPS.get(sub.get("op"))
        if handler is None:
            raise model.OperationError(f"Unknown proposal op {sub.get('op')!r}.")
        results.append(handler(doc, sub, original_by, revision, None) or {})
    prop["status"] = "accepted"
    prop["resolved_at"] = model.now()
    return {"proposal": prop["id"], "status": "accepted", "results": results}


def _op_proposal_reject(doc, op, by, revision, base_revision):
    if by != "user":
        raise model.OperationError("Only the user can reject a staged proposal.")
    proposals = doc.setdefault("proposals", [])
    prop = model.find(proposals, op.get("proposal"), "proposal")
    if prop.get("status") != "pending":
        raise model.OperationError(f"Proposal {prop['id']} is already {prop.get('status')}.")
    prop["status"] = "rejected"
    prop["resolved_at"] = model.now()
    return {"proposal": prop["id"], "status": "rejected"}


def _op_shot_previs(doc, op, by, revision, base_revision):
    shot = model.find(doc["shots"], op.get("shot"), "shot")
    scene = next((sc for sc in doc.get("scenes") or [] if sc.get("id") == shot.get("scene_id")), None)
    if by != "user" and (shot.get("locked") or (scene and scene.get("locked"))):
        raise model.OperationError(f"Shot {shot['id']} is locked by the user.")
    if by != "user" and (rev := op.get("revision", base_revision)) is not None and shot.get("updated_by") == "user" and shot.get("updated_rev", 0) > rev:
        raise model.OperationError(f"The user changed shot {shot['id']} since revision {rev}. Read it again before editing.", current=copy.deepcopy(shot))

    normalize_director_shot(shot)
    previs = shot["previs"]
    changed = False
    slot = op.get("slot")

    if slot is not None:
        if slot not in PREVIS_SLOTS:
            raise model.OperationError(f"Unknown previs slot {slot!r}. Known: {', '.join(PREVIS_SLOTS)}.")
        existing = previs.get(slot)
        if by != "user" and isinstance(existing, dict) and existing.get("locked"):
            raise model.OperationError(f"Shot {shot['id']}: previs {slot} is locked by the user.")

        clear = bool(op.get("clear")) or ("value" in op and op["value"] is None)
        if clear:
            if existing is not None:
                previs[slot] = None
                changed = True
        else:
            raw_item = op.get("item") if isinstance(op.get("item"), dict) else {}
            merged = {**raw_item, **{k: op[k] for k in ("path", "prompt", "tier", "kind", "approved", "locked", "created") if k in op}}
            if by != "user" and ("approved" in merged or "locked" in merged):
                if not any(k in merged for k in ("path", "prompt", "tier")):
                    raise model.OperationError("Only the user can approve or lock previs assets.")
                merged.pop("approved", None)
                merged.pop("locked", None)

            if "path" in merged and merged["path"] is not None:
                safe_path = _validate_previs_path(merged["path"], f"{shot['id']}.previs.{slot}.path")
                default_tier = "rough" if slot == "storyboard" else "refined"
                tier = merged.get("tier") if merged.get("tier") in PREVIS_TIERS else default_tier
                content_changed = not isinstance(existing, dict) or existing.get("path") != safe_path or existing.get("prompt", "") != str(merged.get("prompt", existing.get("prompt", "") if isinstance(existing, dict) else ""))
                entry = {
                    "path": safe_path,
                    "prompt": str(merged.get("prompt") if "prompt" in merged else (existing.get("prompt", "") if isinstance(existing, dict) else "")),
                    "tier": tier,
                    "kind": str(merged.get("kind") or "image"),
                    "approved": bool(merged["approved"]) if (by == "user" and "approved" in merged) else (False if content_changed else bool(existing.get("approved", False) if isinstance(existing, dict) else False)),
                    "locked": bool(merged["locked"]) if (by == "user" and "locked" in merged) else (bool(existing.get("locked", False)) if isinstance(existing, dict) else False),
                    "created": str(merged.get("created") or model.now()),
                    "by": by,
                    **({"source": raw_item["source"]} if by == "user" and isinstance(raw_item.get("source"), dict) else {}),
                }
                if existing != entry:
                    previs[slot] = entry
                    changed = True
            else:
                if not isinstance(existing, dict):
                    raise model.OperationError(f"Shot {shot['id']}: previs {slot} has no image yet; supply 'path' to set one.")
                updated = copy.deepcopy(existing)
                content_changed = False
                if "prompt" in merged and str(merged["prompt"] or "") != updated.get("prompt", ""):
                    updated["prompt"] = str(merged["prompt"] or "")
                    content_changed = True
                if "tier" in merged and merged["tier"] in PREVIS_TIERS and merged["tier"] != updated.get("tier"):
                    updated["tier"] = merged["tier"]
                    content_changed = True
                if by == "user" and "approved" in merged:
                    updated["approved"] = bool(merged["approved"])
                elif content_changed:
                    updated["approved"] = False
                if by == "user" and "locked" in merged:
                    updated["locked"] = bool(merged["locked"])
                if updated != existing:
                    previs[slot] = updated
                    changed = True

    if "notes" in op:
        notes_val = str(op.get("notes") or "")
        if previs.get("notes", "") != notes_val:
            previs["notes"] = notes_val
            changed = True

    if slot is None and "notes" not in op:
        raise model.OperationError("shot_previs requires 'slot' or 'notes'.")

    if changed:
        shot["updated_by"], shot["updated_rev"] = by, revision
    normalize_director_shot(shot)
    return {"shot": shot["id"], "slot": slot, "previs": copy.deepcopy(shot["previs"])}


def _op_promote_previs_keyframe(doc, op, by, revision, base_revision):
    if by != "user":
        raise model.OperationError("Only the user can promote a previs keyframe into shot generation settings.")
    shot = model.find(doc["shots"], op.get("shot"), "shot")
    slot = op.get("slot")
    if slot not in ("start_keyframe", "end_keyframe"):
        raise model.OperationError(
            "Only 'start_keyframe' or 'end_keyframe' can be promoted to render settings (not rough 'storyboard')."
        )
    normalize_director_shot(shot)
    entry = (shot.get("previs") or {}).get(slot)
    if not isinstance(entry, dict) or not entry.get("path"):
        raise model.OperationError(f"Shot {shot['id']} has no {slot} image to promote.")
    safe_path = _validate_previs_path(entry["path"], f"{shot['id']}.previs.{slot}.path")
    replace = bool(op.get("replace", False))
    if slot == "start_keyframe":
        if not replace and (shot.get("continues") or shot.get("start_from")):
            anchor = "continues the previous shot" if shot.get("continues") else f"starts from {shot['start_from'].get('shot')}"
            raise model.OperationError(
                f"Shot {shot['id']} already {anchor}. Clear that anchor or confirm replacement (replace=true) before promoting start_keyframe."
            )
    else:
        if not replace and shot.get("end_on"):
            raise model.OperationError(
                f"Shot {shot['id']} already ends on {shot['end_on'].get('shot')}. Clear end_on or confirm replacement (replace=true) before promoting end_keyframe."
            )
    gen = shot.setdefault("generation", {})
    settings = gen.setdefault("settings", {})
    if op.get("clear_refs"):
        settings.pop("image_refs", None)
        if isinstance(vpt := settings.get("video_prompt_type"), str) and any(ch in vpt for ch in "IKF"):
            cleaned = "".join(ch for ch in vpt if ch not in "IKF")
            if cleaned:
                settings["video_prompt_type"] = cleaned
            else:
                settings.pop("video_prompt_type", None)
    if slot == "start_keyframe":
        settings["image_start"] = safe_path
        if replace:
            shot["start_from"] = None
            shot["continues"] = False
        target_key = "image_start"
    else:
        settings["image_end"] = safe_path
        if replace:
            shot["end_on"] = None
        target_key = "image_end"
    shot["updated_by"], shot["updated_rev"] = by, revision
    return {"shot": shot["id"], "slot": slot, "target_key": target_key, "path": safe_path}


def _production_package():
    from . import production_package
    return production_package


OPS = {
    "director_autonomy": _op_director_autonomy,
    "bible_upsert": _op_bible_upsert,
    "bible_remove": _op_bible_remove,
    "scene_upsert": _op_scene_upsert,
    "scene_remove": _op_scene_remove,
    "shot_tracks": _op_shot_tracks,
    "shot_previs": _op_shot_previs,
    "promote_previs_keyframe": _op_promote_previs_keyframe,
    "director_apply_prompt": lambda *args: _production_package()._apply_prompt(*args),
    "director_package": lambda *args: _production_package()._save_package(*args),
    "proposal_stage": _op_proposal_stage,
    "proposal_accept": _op_proposal_accept,
    "proposal_reject": _op_proposal_reject,
}
