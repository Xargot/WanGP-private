# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Director plans are compiled without opening media, altering shots, or submitting jobs."""
from __future__ import annotations

import copy
import hashlib
import json
import math

from shared.utils.frame_scheduler import default_generation_windows, fit_video_length, generation_window_sizes

from . import production as model, director_mode, templates


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def scene_for(doc, shot):
    return next((scene for scene in doc.get("scenes", []) if scene["id"] == shot.get("scene_id")), {})


def locked(doc, shot):
    return shot.get("locked") or scene_for(doc, shot).get("locked")


def prompt_inputs(doc, shot):
    scene = scene_for(doc, shot)
    bible = doc.get("bible") or {}
    env_ids = {scene.get("environment_id"), (shot.get("start_state") or {}).get("environment_id"),
               (shot.get("end_state") or {}).get("environment_id")} - {None}
    cast_ids = set(shot["cast"])
    return {
        "style": doc["brief"].get("style"), "style_tags": doc["brief"].get("style_tags"),
        "generation_configuration": {key: value for key, value in shot["generation"].items() if key != "settings"},
        "generation_settings": {key: value for key, value in shot["generation"]["settings"].items() if key != "prompt"},
        "template_preferences": doc["brief"].get("templates"),
        "scene": scene,
        "environments": [item for item in bible.get("environments", []) if item["id"] in env_ids],
        "props": [item for item in bible.get("props", []) if not item.get("owner_cast_id") or item["owner_cast_id"] in cast_ids],
        "rules": [item for item in bible.get("continuity_rules", []) if item.get("subject_id") in cast_ids | env_ids | {None}],
        "cast": [member for member in doc["cast"] if member["id"] in cast_ids],
        "shot": {key: shot.get(key) for key in (
            "title", "intent", "camera", "notes", "dialogue", "duration_s", "start_state", "end_state",
            "start_from", "end_on", "continues", "previs", "audio_slice", "cast_photo_pins", *director_mode.TRACK_KEYS,
        )},
    }


def compile_prompt(doc, shot):
    inputs = prompt_inputs(doc, shot)
    scene = inputs["scene"]
    cast = {member["id"]: member["name"] for member in inputs["cast"]}
    parts = []
    def add(label, *values):
        text = ", ".join(str(value).strip() for value in values if value)
        if text:
            parts.append(f"{label}: {text.rstrip('.')}.")
    add("Scene", scene.get("title"), scene.get("summary"), scene.get("lighting"), scene.get("weather"), scene.get("time_of_day"))
    add("Shot", shot.get("intent") if not shot.get("_structured_actions") else "",
        shot.get("camera") if not shot.get("camera_track") else "")
    if shot.get("_structured_actions") and not shot.get("actions"):
        add("Action", "maintain the current blocking without introducing another action")
    for member in inputs["cast"]:
        add(member["name"], member.get("description"))
    for env in inputs["environments"]:
        add("Environment", env.get("name"), env.get("description"), env.get("layout"), env.get("lighting"), env.get("weather"))
    for prop in inputs["props"]:
        add("Prop", prop.get("name"), prop.get("placement"), prop.get("state"))
    repeat = {"once": "perform exactly once", "hold": "hold steadily", "continuous": "keep moving continuously", "repeat": "repeat within this interval"}
    timed = []
    for track in director_mode.TRACK_KEYS:
        for beat in shot.get(track) or []:
            timed.append((float(beat["start_s"]), float(beat["end_s"]), track, beat))
    for start, end, track, beat in sorted(timed, key=lambda item: item[:3]):
        label = f"{start:g}–{end:g}s"
        subject = cast.get(beat.get("subject"), beat.get("subject"))
        if track == "actions":
            add(label, subject, beat.get("action"), beat.get("target_pose"),
                "continue the action already underway without starting it again" if beat.get("_carry")
                else repeat.get(beat.get("repetition", "once")))
        elif track == "camera_track":
            add(f"{label} camera", beat.get("framing"), beat.get("movement"))
        elif track == "expression_track":
            add(f"{label} expression", subject, beat.get("expression"))
        else:
            add(f"{label} audio", beat.get("kind"), beat.get("text"))
    for name, key in (("Opening continuity", "start_state"), ("Closing continuity", "end_state")):
        if shot.get(key):
            add(name, json.dumps(shot[key], ensure_ascii=False, sort_keys=True))
    for rule in inputs["rules"]:
        add("Continuity rule", rule.get("rule"))
    if shot.get("audio_slice"):
        add("Sound", "synchronize the planned vocal performance to the supplied excerpt")
    add("Style", inputs["style"], *(inputs["style_tags"] or []))
    # Native render preparation attaches numbered references in its actual input order.
    return " ".join(parts) or model.compiled_prompt(doc, shot)


def profile(doc, shot, catalog):
    template = templates.render_template(doc, shot, catalog)
    entry = templates.resolve(catalog, template)
    if entry is None:
        return {"template": template, "known": False}
    size = entry.get("window_max") or entry.get("longest_frames") or entry.get("maximum_frames")
    fps = (entry.get("take_frames") or (0, 0, 0))[2]
    frames = entry.get("frames") or ""
    return {
        "template": template, "known": True, "model": entry.get("model_type"), "task": entry["task"],
        "text_to_video": None if entry.get("frame_modes") is None else "T" in entry["frame_modes"],
        "start_frame": "S" in frames, "end_frame": "E" in frames, "continuation": "V" in frames,
        "additional_keyframes": entry.get("image_end_frame_position"),
        "references": entry.get("refs"), "requires_image_refs": entry.get("requires_image_refs"),
        "reference_limit": entry.get("reference_image_limit"), "camera_control": entry.get("camera_control"),
        "reference_video_enabled": entry.get("reference_video_enabled"), "video_guide_label": entry.get("video_guide_label"),
        "template_video_mode": entry.get("reference_video_mode"),
        "pose_control": entry.get("pose_control"), "audio_mode": entry.get("audio_mode"),
        "audio_conditioning": entry.get("audio"), "soundtrack": entry.get("soundtrack"),
        "native_speech": templates.speaks_its_lines(entry),
        "negative_prompt": entry.get("negative_prompt"), "resolution_budget": entry.get("resolution_budget"),
        "resolution_choices": entry.get("resolution_choices"), "fps": fps or None,
        "max_window_seconds": size / fps if size and fps else None,
        "runtime": "Uses WanGP's existing render turn and GPU handoff. Resource use depends on the resolved settings.",
    }


def prompt_preview(doc, shot, catalog):
    findings = director_mode.validate_director_plan(doc, catalog, shot_id=shot["id"])
    blocking = [item for item in findings["timing"] if item["kind"] in (
        "track_out_of_range", "track_overlap", "clip_plan_mismatch", "clip_plan_gap",
    )]
    current = model.shot_prompt(shot)
    source = fingerprint(prompt_inputs(doc, shot))
    capability = profile(doc, shot, catalog)
    required = {letter for letter, used in (
        ("S", shot.get("start_from") or shot["generation"]["settings"].get("image_start")),
        ("E", shot.get("end_on") or shot["generation"]["settings"].get("image_end")),
        ("V", shot.get("continues") or len(shot.get("clip_plan") or []) > 1),
    ) if used}
    if required and not required.issubset(letter for letter, key in
            (("S", "start_frame"), ("E", "end_frame"), ("V", "continuation")) if capability.get(key)):
        alternatives = [templates.entry_name(entry) for entry in catalog
                        if entry["task"] in templates.VIDEO_TASKS and required.issubset(entry.get("frames") or "")]
        if alternatives:
            findings["capabilities"].append({"kind": "compatible_templates", "severity": "info", "shot": shot["id"],
                                             "message": "Templates with the requested frame anchors: " + ", ".join(alternatives[:5])})
    compiled = "" if blocking else compile_prompt(doc, shot)
    return {"shot": shot["id"], "source": source, "current": current, "compiled": compiled,
            "token": fingerprint([source, current, compiled, capability]),
            "locked": bool(locked(doc, shot)), "blocking": blocking, "warnings": findings,
            "capabilities": capability}


def intervals(shot, fps):
    duration = float(shot["duration_s"])
    if not math.isfinite(duration) or duration * fps < .5:
        raise ValueError(f"{shot['id']}: set a positive clip duration.")
    total = round(duration * fps)
    if not shot.get("clip_plan"):
        return [(0, total)]
    result = []
    previous = 0
    for clip in shot["clip_plan"]:
        try:
            start, end = float(clip["start_s"]), float(clip["end_s"])
            first, last = round(start * fps), round(end * fps)
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError(f"{shot['id']}: clip_plan needs finite start_s and end_s.") from None
        if not math.isclose(start, previous / fps, abs_tol=.5 / fps) or first != previous or last <= first:
            raise ValueError(f"{shot['id']}: clip_plan must be ordered and contiguous without gaps or overlaps.")
        result.append((first, last))
        previous = last
    if previous != total:
        raise ValueError(f"{shot['id']}: clip_plan must cover the entire shot.")
    return result


def clip_shot(doc, original, entry, first, last, total):
    fps = entry["take_frames"][2]
    shot = copy.deepcopy(original)
    shot["duration_s"] = (last - first) / fps
    shot["clip_plan"] = []
    shot["_clip"] = first != 0 or last != total
    if shot["_clip"]:
        shot["trim"] = None
    settings = shot["generation"]["settings"]
    if shot["_clip"]:
        shot["_structured_actions"] = bool(original.get("actions"))
        for key in ("video_length", "duration_seconds"):
            settings.pop(key, None)
        if first:
            shot.update(continues=True, start_from=None, start_state={})
            settings.pop("image_start", None)
        if last != total:
            shot.update(end_on=None, end_state={})
            settings.pop("image_end", None)
        for track in director_mode.TRACK_KEYS:
            beats = []
            for item in shot[track]:
                start, end = float(item["start_s"]), float(item["end_s"])
                lo, hi = max(start, first / fps), min(end, last / fps)
                if hi <= lo:
                    continue
                beat = {**item, "start_s": lo - first / fps, "end_s": hi - first / fps}
                if track == "actions" and item.get("repetition", "once") == "once" and start < first / fps:
                    beat["_carry"] = True
                beats.append(beat)
            shot[track] = beats
        if cue := shot.get("audio_slice"):
            start = cue[0] + first / fps
            stop = min(cue[1], cue[0] + last / fps)
            if stop <= start or stop - start < shot["duration_s"] - 1 / fps:
                raise ValueError(f"{shot['id']}: song cue does not cover every clip.")
            shot["audio_slice"] = [round(start, 6), round(stop, 6)]
        if part := shot.get("audio_part"):
            start = part[0] + first / fps
            stop = start + shot["duration_s"]
            if part[1] is not None and stop > part[1] + 1 / fps:
                raise ValueError(f"{shot['id']}: custom audio trim does not cover every clip.")
            shot["audio_part"] = [start, min(stop, part[1]) if part[1] is not None else stop]
        elif settings.get("audio_guide") and not shot.get("audio_slice"):
            raise ValueError(f"{shot['id']}: set an explicit audio trim before splitting a custom recording.")
    return shot


def check_fps(shot_id, settings, fps):
    forced = str(settings.get("force_fps") or "").strip()
    if forced in ("", "auto", "source", "control", "0"):
        return
    try:
        matches = abs(float(forced) - fps) <= .01
    except ValueError:
        matches = False
    if not matches:
        raise ValueError(f"{shot_id}: the saved FPS differs from the template's {fps:g} fps. Select a matching template or clear the FPS override.")


def window_check(doc, shot, entry, frames):
    settings = shot["generation"]["settings"]
    fps = entry["take_frames"][2]
    check_fps(shot["id"], settings, fps)
    if settings.get("model_type") and entry.get("model_type") and settings["model_type"] != entry["model_type"]:
        raise ValueError(f"{shot['id']}: choose a template for the saved model override so its capabilities can be checked.")
    wanted = "".join(letter for letter, used in (
        ("S", shot.get("start_from") or settings.get("image_start")), ("V", shot.get("continues")),
        ("E", shot.get("end_on") or settings.get("image_end")),
    ) if used)
    missing = set(wanted) - set(entry.get("frames") or "")
    if missing:
        raise ValueError(f"{shot['id']}: {entry['name']} cannot handle {'/'.join(sorted(missing))} frame guidance. Choose a compatible template.")
    if shot.get("audio_slice") and not (entry.get("audio") or entry.get("soundtrack")):
        raise ValueError(f"{shot['id']}: {entry['name']} cannot follow the planned song cue.")
    limit = entry.get("window_max") or entry.get("longest_frames") or entry.get("maximum_frames")
    if not limit:
        if shot["_clip"]:
            raise ValueError(f"{shot['id']}: the backend does not declare a single-window limit for this clip plan.")
        return
    backend = templates._scheduler_model_def(entry)
    minimum, stride, _ = entry["take_frames"]
    offset = backend["frames_offset"]
    overlap = templates.continuation_overlap(entry, settings) if "V" in wanted else 0
    size, reuse, discard = generation_window_sizes(
        backend, min(int(limit), int(settings.get("sliding_window_size") or entry.get("longest_frames") or limit)),
        overlap, int(settings.get("sliding_window_discard_last_frames") or 0),
    )
    if overlap and reuse != overlap:
        raise ValueError(f"{shot['id']}: its continuation overlap does not fit the chosen window.")
    if "V" in wanted:
        if overlap <= 0:
            raise ValueError(f"{shot['id']}: continuation needs a positive overlap on this model.")
        settings.pop("duration_seconds", None)
        settings["video_length"] = templates.continuation_video_length(doc, shot, entry)
        settings["sliding_window_overlap"] = overlap
    else:
        from shared.api import apply_video_length_duration
        apply_video_length_duration(settings, backend)
        if "video_length" not in settings:
            seconds = settings.pop("duration_seconds", None)
            settings["video_length"] = frames if seconds is None else round(float(seconds) * fps)
    requested = int(settings["video_length"])
    length = fit_video_length(requested, minimum, stride, offset)
    required = frames + bool(overlap)
    if length < required:
        if overlap or shot["_clip"]:
            raise ValueError(f"{shot['id']}: {entry['name']}'s frame grid is too short for the planned clip.")
        if requested != frames:
            raise ValueError(f"{shot['id']}: the saved generation length is shorter than its planned clip.")
        length += stride
        settings["video_length"] = length
    if not backend["sliding_window"]:
        fits = frames <= size
    elif size <= backend["latent_size"]:
        fits = False
    else:
        windows = default_generation_windows(backend, total_frames=length, window_size=size, overlap=reuse,
                                             discard=discard, available_overlap=overlap, has_source=bool(overlap),
                                             output_frame_policy=backend.get("frame_scheduler_output_policy"))
        fits = len(windows) == 1
    if not fits and (shot["_clip"] or "E" in wanted or not backend["sliding_window"]):
        raise ValueError(f"{shot['id']}: clip exceeds {entry['name']}'s usable single window ({size / fps:g}s before overlap). Split it or change its template.")


def accepted(doc, shot):
    take = model.chosen_take(shot)
    if not take or model.stale_frames(doc, shot):
        return None
    verdict = take.get("verdict") or {}
    if verdict.get("by") == "user":
        return take if verdict.get("ok") else None
    if not doc["brief"].get("review_before_edit") and verdict.get("ok") is not False and (take.get("inspection") or {}).get("outcome") == "pass":
        return take
    return None


def take_identity(take, shot):
    return fingerprint([take.get(key) for key in ("id", "path", "created", "duration_s", "fps")] + [shot.get("trim")])


def dependencies(doc, shot):
    edges = []
    if shot.get("continues"):
        before = model.previous_shot(doc, shot)
        if before is None:
            raise ValueError(f"{shot['id']}: no previous shot to continue.")
        edges.append({"shot": before["id"], "role": "continue", "at": "end"})
    for key in ("start_from", "end_on"):
        if link := shot.get(key):
            edges.append({"shot": link["shot"], "role": key, "at": link["at"]})
    for slot, key in (("start_keyframe", "image_start"), ("end_keyframe", "image_end")):
        item = (shot.get("previs") or {}).get(slot)
        value = shot["generation"]["settings"].get(key)
        if isinstance(item, dict) and value and (item["path"] == value or isinstance(value, list) and item["path"] in value):
            if origin := item.get("source"):
                edges.append({**origin, "role": key, "promoted": item["path"]})
    return edges


def build(doc, catalog, shot_ids=None):
    shots = {shot["id"]: shot for shot in doc["shots"]}
    chosen = list(dict.fromkeys(shot_ids)) if shot_ids is not None else [
        shot["id"] for shot in shots.values() if shot.get("included", True)
        and shot["generation"].get("template") != templates.DRAWN and not accepted(doc, shot)
    ]
    if not chosen:
        raise ValueError("Select a shot that needs production.")
    chosen_set = set(chosen)
    ordered, active, edges_by_shot, upstream = [], set(), {}, {}

    def visit(sid):
        if sid in active:
            raise ValueError(f"Frame dependencies form a cycle at {sid}.")
        if sid in ordered:
            return
        shot = model.find(doc["shots"], sid, "shot")
        active.add(sid)
        edges_by_shot[sid] = dependencies(doc, shot)
        for edge in edges_by_shot[sid]:
            source_id = edge["shot"]
            if source_id in chosen_set:
                visit(source_id)
            else:
                source = model.find(doc["shots"], source_id, "shot")
                take = accepted(doc, source)
                if take is None:
                    raise ValueError(f"{sid} needs an accepted take of {source_id}. Include it in the package or review its take.")
                upstream[source_id] = take_identity(take, source)
        active.remove(sid)
        ordered.append(sid)

    for sid in chosen:
        visit(sid)
    steps = []
    for sid in ordered:
        shot = shots[sid]
        if locked(doc, shot):
            raise ValueError(f"{sid} is locked. Unlock it or use its accepted take.")
        if shot.get("source_range"):
            raise ValueError(f"{sid}: use the native remake workflow for source-range shots.")
        trim = model._trim_of(shot)
        has_trim = bool(trim[0] or (trim[1] is not None and trim[1] < float(shot["duration_s"]) - 0.001))
        if len(shot.get("clip_plan") or []) > 1 and has_trim:
            raise ValueError(f"{sid}: clear the shot's trim before splitting it across multiple package clips.")
        if model.take_length(doc, shot) > float(shot["duration_s"]) + 0.001:
            raise ValueError(f"{sid}: its song transition or trim needs extra footage beyond the shot. Render it on the Board or choose a cut for the package.")
        preview = prompt_preview(doc, shot, catalog)
        if preview["blocking"]:
            raise ValueError(preview["blocking"][0]["message"])
        template = preview["capabilities"]["template"]
        entry = templates.resolve(catalog, template)
        if not entry or entry["task"] not in templates.VIDEO_TASKS or not ((entry.get("take_frames") or [0, 0, 0])[2]):
            raise ValueError(f"{sid}: choose a registered video template with a declared frame rate.")
        fps = entry["take_frames"][2]
        spans = intervals(shot, fps)
        current = preview["current"]
        manual = bool(current and current != (shot.get("director_prompt") or {}).get("text"))
        if len(spans) > 1 and manual and shot.get("actions"):
            raise ValueError(f"{sid}: preview and apply the structured prompt before splitting timed actions across clips.")
        for index, (first, last) in enumerate(spans, 1):
            clip = clip_shot(doc, shot, entry, first, last, spans[-1][1])
            clip["generation"]["settings"]["template"] = template
            prompt = current if manual else compile_prompt(doc, clip)
            if not str(prompt or "").strip():
                raise ValueError(f"{sid}: write shot direction or apply a prompt before production.")
            clip["generation"]["settings"]["prompt"] = prompt
            window_check(doc, clip, entry, last - first)
            external = [edge for edge in edges_by_shot[sid] if
                        index == (len(spans) if edge["role"] in ("end_on", "image_end") else 1)]
            linked = external + ([{"step": f"{sid}:{index - 1}", "role": "continue", "at": "end"}] if index > 1 else [])
            step = {"id": f"{sid}:{index}", "shot": sid, "first": first, "last": last, "count": len(spans), "fps": fps,
                    "dependencies": linked, "clip": clip, "prompt_source": "saved" if manual else "compiled",
                    "capabilities": preview["capabilities"], "warnings": preview["warnings"],
                    "source": preview["source"]}
            # Take and queue state are intentionally not part of the reviewed creative inputs.
            step["clip"] = {key: value for key, value in clip.items() if key not in (
                "takes", "status", "chosen_take", "updated_rev", "updated_by", "stale",
            )}
            step["key"] = fingerprint(step)
            steps.append(step)
    package = {"shots": chosen, "steps": steps, "upstream": upstream, "bible": copy.deepcopy(doc.get("bible") or {}),
               "song": doc["brief"].get("song"), "review": bool(doc["brief"].get("review_before_edit")),
               "format": {key: doc["brief"].get(key) for key in ("aspect", "draft_resolution", "resolution", "templates")}}
    return {**package, "id": fingerprint(package)}


def _apply_prompt(doc, op, by, revision, base_revision):
    shot = model.find(doc["shots"], op.get("shot"), "shot")
    if locked(doc, shot):
        raise model.OperationError(f"{shot['id']} is locked. Unlock it before applying a prompt.")
    if op.get("source") != fingerprint(prompt_inputs(doc, shot)) or op.get("previous") != model.shot_prompt(shot):
        raise model.OperationError("This prompt preview is stale. Preview the current shot again.")
    text = op.get("prompt")
    if not isinstance(text, str) or not text.strip():
        raise model.OperationError("The compiled prompt is empty.")
    shot["generation"]["settings"]["prompt"] = text
    shot["director_prompt"] = {"text": text, "source": op["source"]}
    shot["approved"] = False
    shot["updated_rev"], shot["updated_by"] = revision, by
    return {"shot": shot["id"]}


def _save_package(doc, op, by, revision, base_revision):
    if by != "system":
        raise model.OperationError("Production packages are written only by the Director package controls.")
    package = copy.deepcopy(op["package"])
    if publish := op.get("publish"):
        shot = model.find(doc["shots"], publish["shot"], "shot")
        take = model._add_take(shot, publish["take"], "system")
        verdict = {"shot": shot["id"], "take": take["id"]}
        if publish["user_reviewed"]:
            model._op_verdict(doc, {**verdict, "ok": True, "note": "The package's clips were accepted."},
                              "user", revision, base_revision)
        else:
            model._op_inspect_take(doc, {**verdict, "inspection": {"outcome": "pass", "note": "The package's clips passed review."}},
                                   "system", revision, base_revision)
        package["outputs"][shot["id"]] = {"receipt": [take_identity(take, shot), publish["asset_key"]], "take": take["id"]}
    doc["director_package"] = package
    return {"package": package["plan"]["id"]}
