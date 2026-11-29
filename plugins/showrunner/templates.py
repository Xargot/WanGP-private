# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Which Deepy template makes each kind of shot or media of a production: the director's advice, the user's picks and the warnings.

A start image becomes the first frame of the shot (its framing, aspect and setting leak into it), so recurring people go through
reference images. The catalog is each Deepy category's template list as Deepy's settings show it; nothing here names a model."""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any

from . import production as model

VIDEO_TASKS = ("gen_video", "gen_video_with_speech", "gen_video_with_refs")
EDIT_TASKS = ("swap_video", "edit_video")  # they change a remake's source video: never offered for a shot made from nothing
DRAWN ="draw_svg"  # the template of a shot the director draws (a card, a diagram, a map) and records with record_take
SHOT_RANGE_MARGIN_S = 0.5  # a model's lengths come in steps: the nearest one to the user's range is not outside it
LIP_SYNC_WORDS = re.compile(r"\s+with natural lip[- ]movements?(?:\s+synchronized)?", re.I)  # for a face that follows a recording
WORD_S, SPARE_S = 0.4, 2.0  # a word's time when a model says it, and the time left in a shot past which it adds words of its own (measured on H3)
LANGUAGE_NAMES = {"ar": "Arabic", "de": "German", "en": "English", "es": "Spanish", "fr": "French", "hi": "Hindi", "it": "Italian", "ja": "Japanese", "ko": "Korean",
                  "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "tr": "Turkish", "zh": "Chinese"}  # the brief's language, as a prompt names it
RULE = ("Shots that show a cast member take that member's pictures as reference images (a template whose inputs include references), "
        "not as image_start: a start image becomes the shot's first frame, so its framing, aspect and setting leak into the shot. "
        "Lip-synced shots also need a template that takes the song slice as driving audio.")
PROMPT_RULES_NOTE = ("user_prompt_rules are the user's own rules for the prompts written with these templates: follow them in every prompt you write for one "
                     "(shots, pictures, songs, voices). What the user asks in the chat comes first.")
# The kinds of shots and media the user picks a template for, one per Deepy category in the order of Deepy's settings: the advice key,
# the category, and what the showrunner makes with its template (shown under the category's name).
ROLES = (
    {"id": "images", "task": "gen_image", "hint": "Stills, illustrated pages and backgrounds"},
    {"id": "image_edits", "task": "edit_image", "hint": "The cast's reference pictures and looks, made from their photos"},
    # Its own Auto, not Deepy's image editor: H3-Image keeps poses and expressions and handles several people with someone staying
    # (12 draws of two remakes: 8 clean against Klein's 9, Viggle Image Swap's 2 and Qwen 2.1 Turbo's swaps that left people unchanged: specs).
    {"id": "frame_painter", "task": "edit_image", "label": "Frame Painter", "hint": "A remake's frames where people are replaced by the cast, painted before the video",
     "auto_template": "edit_image/H3-Image Pruned 6 Steps"},
    {"id": "shots_without_cast", "task": "gen_video", "hint": "Shots without the cast: landscapes, objects, crowds, inserts"},
    {"id": "cast_shots_lip_synced", "task": "gen_video_with_speech", "hint": "Shots where someone sings or speaks, lip-synced to the song or to their line"},
    {"id": "cast_shots", "task": "gen_video_with_refs", "hint": "Shots with the cast, keeping each person's face, hair and outfit from their pictures"},
    {"id": "people_edits", "task": "swap_video", "hint": "A remake's shots where people or characters are replaced"},
    {"id": "scene_edits", "task": "edit_video", "hint": "A remake's shots where objects, the setting, weather or light change"},
    {"id": "music", "task": "gen_song", "hint": "The songs and scores the showrunner composes"},
    {"id": "voices", "task": "gen_speech_from_description", "hint": "Each speaker's voice, made once from the voice described on their cast card"},
    {"id": "cloned_voices", "task": "gen_speech_from_sample", "hint": "Every spoken line (dialogue, narration), in its speaker's voice"},
)
ROLE_IDS = tuple(role["id"] for role in ROLES)
TASKS = {role["id"]: role["task"] for role in ROLES}
REMAKE_ROLES = ("people_edits", "scene_edits", "frame_painter")  # used by remakes alone


def planned_length(doc: dict[str, Any], shot: dict[str, Any], entry: dict[str, Any] | None, *, for_render: bool = False) -> dict[str, str]:
    """The length a video shot asks of its generation, unless its settings name one: what the edit uses of its take. Without it, the take lasts
    as long as the template's example and the edit throws the rest away (10 s rendered for a 3.4 s shot)."""
    length = model.take_length(doc, shot)
    if entry is None or entry["task"] not in VIDEO_TASKS or length <= 0 or {"video_length", "duration_seconds"} & set(shot["generation"].get("settings") or {}):
        return {}
    settings = {"video_length": f"{math.ceil(length * 1000) / 1000:g}s"}
    if for_render:
        check_song_render_length(doc, shot, entry, settings)
    return settings


def check_song_render_length(doc, shot, entry, settings, *, shared_frames=0):
    if not doc["brief"].get("song") or not shot.get("audio_slice") or not entry or entry["task"] not in VIDEO_TASKS:
        return
    from shared.api import _SECONDS_FRAME_COUNT_RE

    start, end = shot["audio_slice"]
    cue_length = end - start
    fps = (entry.get("take_frames") or (0, 0, 0))[2]
    try:
        forced = float(settings.get("force_fps"))
        if math.isfinite(forced) and forced > 0:
            fps = forced
    except (TypeError, ValueError):
        pass
    lengths = []
    value = settings.get("video_length")
    if isinstance(value, str) and (match := _SECONDS_FRAME_COUNT_RE.fullmatch(value)):
        lengths.append(float(match[1]))
    elif value is not None and fps:
        lengths.append(float(value) / fps)
    if settings.get("duration_seconds") is not None:
        lengths.append(float(settings["duration_seconds"]))
    length = max(lengths, default=0) - (shared_frames / fps if fps else 0)
    # Allow a transition tail and frame alignment while rejecting a whole-song duration.
    if length > cue_length + 2:
        raise ValueError(f"{shot['id']}: {length:g} s planned render exceeds its {cue_length:g} s song cue. "
                         "Correct the shot duration, trim, or generation length before rendering.")


def entry_name(entry: dict[str, Any]) -> str:
    return f"{entry['task']}/{entry['name']}"


def resolve(catalog: list[dict[str, Any]], template: str | None) -> dict[str, Any] | None:
    """The catalog entry of "task" (its default) or "task/name"."""
    task, _, name = str(template or "").partition("/")
    name = name.strip()
    for entry in catalog:
        if entry["task"] == task and (entry["name"].casefold() == name.casefold() if name else entry["default"]):
            return entry
    return None


def role_of(entry: dict[str, Any]) -> str | None:
    """The kind of shot or media a template makes: its Deepy category's."""
    return next((role["id"] for role in ROLES if role["task"] == entry["task"]), None)


def _fits(role: str, entry: dict[str, Any]) -> bool:
    return entry["task"] == TASKS[role]


def automatic(catalog: list[dict[str, Any]]) -> dict[str, str]:
    """The template of each role when the user picks none: the one selected in Deepy's settings for its category, or the role's own."""
    return {role["id"]: entry_name(entry) for role in ROLES if (entry := resolve(catalog, role.get("auto_template") or role["task"])) is not None}


def chosen(doc: dict[str, Any], catalog: list[dict[str, Any]]) -> dict[str, str]:
    """The user's picks that are still templates of their category."""
    picks = doc["brief"].get("templates") or {}
    return {role: template for role, template in picks.items() if role in ROLE_IDS and (entry := resolve(catalog, template)) is not None and _fits(role, entry)}


def named(doc: dict[str, Any]) -> list[str]:
    """The templates a production names (its picks and its shots'): the catalog keeps listing a custom one that Deepy's settings dropped."""
    return [
        *(doc["brief"].get("templates") or {}).values(),
        *(shot["generation"].get("template") for shot in doc["shots"]),
        *((shot["generation"].get("settings") or {}).get("template") for shot in doc["shots"] if (shot["generation"].get("settings") or {}).get("template")),
    ]


def effective(doc: dict[str, Any], catalog: list[dict[str, Any]]) -> dict[str, str]:
    return {**automatic(catalog), **chosen(doc, catalog)}


def choices(doc: dict[str, Any], catalog: list[dict[str, Any]], rules: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """The picker: every role under its Deepy category's name, with that category's templates (and the user's prompt rules for each), the
    automatic one and the user's pick."""
    auto, picks, rules = automatic(catalog), chosen(doc, catalog), rules or {}
    return [{**role, "label": role.get("label") or next(entry["category"] for entry in catalog if _fits(role["id"], entry)), "auto": auto.get(role["id"]), "value": picks.get(role["id"]),
             "choices": [{"value": entry_name(entry), "label": entry.get("label") or entry["name"], "refs": entry.get("refs", False), "audio": entry.get("audio", False), "speaks": speaks_its_lines(entry),
                          "rules": rules.get(entry_name(entry), ""), "frames": entry.get("frames", ""), **_window_seconds(entry)}
                         for entry in catalog if _fits(role["id"], entry)]}
            for role in ROLES if any(_fits(role["id"], entry) for entry in catalog)]


def _window_seconds(entry: dict[str, Any]) -> dict[str, float]:
    """The longest window of a template's model and the overlap a continuation shares, in seconds: the page offers to split a shot whose end picture lies past it."""
    largest = entry.get("window_max") or entry.get("longest_frames")
    fps = (entry.get("take_frames") or [0, 1, 0])[2]
    return {"window_s": round(largest / fps, 3), "overlap_s": round((entry.get("overlap") or 0) / fps, 3)} if largest and fps and "E" in entry.get("frames", "") else {}


def pick(picks: dict[str, str], catalog: list[dict[str, Any]], role: str, template: str | None) -> dict[str, str]:
    """`picks` with `template` as the role's pick (None: automatic again)."""
    if role not in ROLE_IDS:
        raise ValueError(f"Unknown template role {role!r}. Known: {', '.join(ROLE_IDS)}.")
    entry = resolve(catalog, template) if template else None
    if template and (entry is None or not _fits(role, entry)):
        raise ValueError(f"{template} is not a template for {role}.")
    return {key: value for key, value in picks.items() if key != role} | ({role: entry_name(entry)} if entry else {})


def choose(doc: dict[str, Any], catalog: list[dict[str, Any]], role: str, template: str | None) -> list[dict[str, Any]]:
    """The operations that make `template` the role's pick (None: automatic again). Shots still on the role's previous template follow it;
    shots given another template one by one keep theirs."""
    before = effective(doc, catalog).get(role)
    picks = pick(doc["brief"].get("templates") or {}, catalog, role, template)
    ops = [{"op": "brief", "fields": {"templates": picks}}]
    after = effective({**doc, "brief": {**doc["brief"], "templates": picks}}, catalog).get(role)
    if role in ("cast_shots", "cast_shots_lip_synced", "shots_without_cast") and before and after and after != before:
        previous = resolve(catalog, before)
        ops += [{"op": "update_shot", "shot": shot["id"], "fields": {"generation": {"template": after}}} for shot in doc["shots"]
                if not shot.get("locked") and resolve(catalog, shot["generation"].get("template")) is previous]
    return ops


def speaks_its_lines(entry: dict[str, Any] | None) -> bool:
    """A template whose model voices words written in its prompt and follows no audio given to it."""
    return bool(entry and entry.get("spoken_line") and not entry["audio"])


def own_audio(shot: dict[str, Any]) -> bool:
    """The shot follows audio of the user's: its own audio_guide (Use my audio), or their recording of a line said by someone it shows."""
    return bool((shot["generation"].get("settings") or {}).get("audio_guide") and not shot.get("audio_slice")
                or any(line.get("own") and line.get("audio") and line.get("speaker") in (shot.get("cast") or []) for line in shot.get("dialogue") or []))


def model_speaks(doc: dict[str, Any], shot: dict[str, Any], entry: dict[str, Any] | None) -> bool:
    """The user's Voices choice holds for this shot: its own model says its lines, and nothing is recorded. A cut on the song has lyrics, and a shot given audio of its own
    (an audio_guide, or the user's recording of a line) follows it."""
    return bool(doc["brief"].get("voices_from_model")) and speaks_its_lines(entry) and not cut_on_the_song(doc) and not shot.get("audio_slice") and not own_audio(shot)


def voicing_template(doc: dict[str, Any], catalog: list[dict[str, Any]], shown: bool) -> str | None:
    """The template of a shot whose model says its lines: the brief's for what the shot shows when its model can, else the first that can."""
    wanted = resolve(catalog, effective(doc, catalog).get("cast_shots" if shown else "shots_without_cast"))
    entries = [wanted, *(entry for entry in catalog if entry["task"] in VIDEO_TASKS and (entry["refs"] or not shown))]
    return next((entry_name(entry) for entry in entries if speaks_its_lines(entry)), None)


def with_spoken_lines(doc: dict[str, Any], shot: dict[str, Any], entry: dict[str, Any], prompt: str) -> str:
    """A shot's prompt with the lines its model says, as its model reads them, before what the prompt says about the sound. The speaker's described voice goes with them, the one thing
    that carries a voice from shot to shot, and the card of a speaker on screen whom the prompt does not name: the lines name people, and a prompt may only describe them. A line the prompt
    already has stays where it is. The showrunner's words for a recording go; a prompt the user changed keeps what it says."""
    if shot.get("updated_by") != "user":
        prompt = LIP_SYNC_WORDS.sub("", prompt)
    code, form = str(doc["brief"].get("language") or "en")[:2].lower(), entry["spoken_line"]
    ids, voices, lines = {}, [], []
    for line in shot.get("dialogue") or []:
        if not str(line.get("line") or "").strip() or model.says(prompt, line["line"]):
            continue
        member = model.speaker(doc, line["speaker"])
        name = member["name"] if member and member["name"] else "A voice"
        card = model.without_quoted_words(str((member or {}).get("description") or "")).rstrip(".")
        if line["speaker"] not in ids and card and line["speaker"] in (shot.get("cast") or []) and not re.search(rf"\b{re.escape(name)}\b", prompt, re.I):
            voices.append(f"{name}: {card}.")
        if line["speaker"] not in ids and member and str(member.get("voice_description") or "").strip():
            voices.append(f"{name}'s voice: {member['voice_description'].strip().rstrip('.')}.")
        number = ids.setdefault(line["speaker"], len(ids) + 1)
        note = str(line.get("note") or "").strip()
        lines.append(("" if line["speaker"] in (shot.get("cast") or []) else "Off screen, ")
                     + form["line"].format(speaker=name, note=f", {note}," if note else "", id=f"S{number}", language=LANGUAGE_NAMES.get(code, code), line=line["line"].strip()))
    if not lines:
        return prompt
    text = " ".join([*voices, *lines])
    at = prompt.find(form["before"]) if form.get("before") else -1
    closed = lambda part: part if part[-1:] in (".", "!", "?", ":", ";", "") else f"{part}."  # a prompt may end without its full stop: the lines start a sentence
    return f"{closed(prompt[:at].rstrip())} {text}\n{prompt[at:]}" if at >= 0 else f"{closed(prompt.rstrip())} {text}"


def speech_settings(entry: dict[str, Any], text: str, *, note: str = "", description: str = "", sample: str | None = None, sample_text: str = "") -> dict[str, Any]:
    """Settings of one spoken line for a speech template: the words, with the delivery note as a leading cue for the models that perform
    cues; the voice from a sample (with its transcript for the models that read one) or from a description."""
    family = str(entry.get("model_type") or "")
    cues = family.startswith(("fish_", "index_tts"))
    settings = {"template": entry_name(entry), "prompt": f"[{note}] {text}" if note and cues else text}
    if sample:
        settings["audio_guide"] = sample
        if sample_text and family.startswith("fish_"):
            settings["alt_prompt"] = sample_text
    elif description:
        if family.startswith("fish_"):  # a direction the model performs: the voice it invents follows it
            settings["prompt"] = f"[{description}] {text}"
        else:
            settings["alt_prompt"] = description
    return settings


def cast_with_pictures(doc: dict[str, Any]) -> list[str]:
    return [member["id"] for member in doc["cast"] if member.get("images") or member.get("master")]


def lip_synced_with_cast(picks: dict[str, str], catalog: list[dict[str, Any]]) -> str | None:
    """The template of lip-synced shots that show the cast: Video With Speech's when it takes the cast's pictures, else Video Generator with
    Ref.'s when its model can follow a soundtrack (render then gives it the song slice or the spoken line as one)."""
    entries = [resolve(catalog, picks.get(role)) for role in ("cast_shots_lip_synced", "cast_shots")]
    return next((entry_name(entry) for entry in entries if entry and entry["refs"] and (entry["audio"] or entry["soundtrack"])), None)


def cut_on_the_song(doc: dict[str, Any]) -> bool:
    return doc["brief"].get("kind") == "music_video" or model.on_the_song(doc)


def _seconds(frames: int, fps: float) -> float:
    return math.floor(frames / fps * 1000) / 1000  # rounded down: the model rounds a length up to its next frame count, which is this one


def take_lengths(entry: dict[str, Any], count: int = 5) -> list[float]:
    """The lengths a template's model really makes, shortest first: its first length, then its frame steps."""
    first, step, fps = entry["take_frames"]
    return [_seconds(first + index * step, fps) for index in range(count)]


def take_lengths_in_range(entry: dict[str, Any], low: float | None, high: float | None) -> list[float]:
    """The lengths a template's model really makes inside the user's range, up to its longest window unless its model continues a take past it
    (sliding windows: WanGP joins the windows into one take); the nearest one when none falls inside."""
    first, step, fps = entry["take_frames"]
    last = entry["longest_frames"] or first + 4 * step
    if entry["sliding_window"] and high:
        last = max(last, math.ceil(high * fps))
    lengths = [_seconds(frames, fps) for frames in range(first, last + 1, step)]
    margin = step / fps / 2  # what the model makes nearest to the end of the range
    inside = [length for length in lengths if (low is None or length >= low - margin) and (high is None or length <= high + margin)]
    return inside or [min(lengths, key=lambda length: abs(length - (low or high)))]


def outside_shot_range(doc: dict[str, Any], duration: float) -> bool:
    low, high = model.shot_range(doc)
    return bool(low and duration < low - SHOT_RANGE_MARGIN_S or high and duration > high + SHOT_RANGE_MARGIN_S)


def whole_take(doc: dict[str, Any], catalog: list[dict[str, Any]], shot: dict[str, Any]) -> float:
    """The nearest length a shot's model really makes when the shot's plan is another one, else 0: the edit plays a take from its start, so a shot shorter than its take
    would lose the end of its action. A speaking shot ends after its line (the model fills what follows with invented words), the song decides the cuts of a music video
    (its bars and lines are often shorter, and a lip-synced shot only loses the silence after its slice), and what the user set stays."""
    entry = resolve(catalog, shot["generation"].get("template"))
    if entry is None or entry["task"] not in VIDEO_TASKS or shot.get("locked") or shot.get("updated_by") == "user" or cut_on_the_song(doc) or shot.get("audio_slice") or own_audio(shot):
        return 0.0
    speaks = entry["audio"] or entry["soundtrack"] and any(line.get("speaker") in (shot.get("cast") or []) for line in shot.get("dialogue") or [])
    if speaks and shot.get("dialogue") and not shot.get("audio_slice") and not model_speaks(doc, shot, entry):
        return 0.0
    if entry["shortest_s"] < 1:  # its model has no first length: it makes the length it is asked for
        return 0.0
    first, step, fps = entry["take_frames"]
    planned = float(shot.get("duration_s") or 0.0)
    length = _seconds(first + max(0, round((planned * fps - first) / step)) * step, fps)
    return length if abs(length - planned) > 0.01 else 0.0


def soundtrack_choice(model_def: dict[str, Any]) -> str:
    """A model's audio choice that keeps an audio_guide as the soundtrack its picture follows: the one with S (H3, LTX-2), else A where the input
    audio is the output's (Viggle); "" when it has none."""
    choices = (model_def.get("audio_prompt_type_sources") or {}).get("selection") or []
    return next((choice for choice in choices if "A" in choice and "S" in choice), "") or ("A" if model_def.get("output_audio_is_input_audio") and "A" in choices else "")


def soundtrack_letters(shot: dict[str, Any], entry: dict[str, Any] | None, settings: dict[str, Any]) -> str:
    """The audio choice a shot's settings take from its model, "" to keep theirs: the one that keeps the driving audio as the soundtrack,
    always on a shot driven by the song or by audio of the user's (whatever a template or the director chose, its lips must follow the sound the
    cut plays: a template's audio references would take it for a voice to imitate), and on a reference template given audio with no audio choice."""
    if entry is None or not entry["soundtrack"] or not settings.get("audio_guide"):
        return ""
    return entry["soundtrack"] if shot.get("audio_slice") or own_audio(shot) or not entry["audio"] and not settings.get("audio_prompt_type") else ""


_VOCAL_PERFORMANCE = re.compile(r"\b(?:sings|singing|raps|rapping|lip[- ]syn[ck](?:s|ing)?)\b", re.I)
_NO_VOCAL_PERFORMANCE = re.compile(
    r"\b(?:no|without)\s+(?:singing|rapping|lip[- ]sync(?:ing)?)\b"
    r"|\b(?:does not|doesn't)\s+(?:sing|rap)\b|\b(?:mouth|lips) (?:stays?|remains?) closed\b", re.I)
_RETAKE_LIP_CUE = "Keep the on-camera vocal performance, with mouth movements synchronized to the supplied song."


def with_song_retake_prompt(doc: dict[str, Any], shot: dict[str, Any], prompt: str) -> str:
    """Keep an established vocal performance when a visual redo rewrites the prompt."""
    if not prompt or not model.on_the_song(doc) or not model.has_lips(doc, shot) or _RETAKE_LIP_CUE in prompt:
        return prompt
    if _NO_VOCAL_PERFORMANCE.search(prompt) or _NO_VOCAL_PERFORMANCE.search(str(shot.get("intent") or "")):
        return prompt
    prior = next((settings for take in shot.get("takes") or []
                  if (settings := take.get("settings") or {}).get("audio_guide")), {})
    original = str(prior.get("prompt") or "")
    if _VOCAL_PERFORMANCE.search(original) and not _NO_VOCAL_PERFORMANCE.search(original):
        return f"{prompt.rstrip()}\n{_RETAKE_LIP_CUE}"
    return prompt


def render_template(doc: dict[str, Any], shot: dict[str, Any], catalog: list[dict[str, Any]]) -> str:
    """Resolve the saved override first, then the shot or production default."""
    generation = shot["generation"]
    settings = generation.get("settings") or {}
    if "template" in settings:
        return settings["template"]
    template = generation.get("template") or "gen_video"
    return (template_for(doc, shot, catalog) or template) if template == "gen_video" else template


def shot_entry(doc: dict[str, Any], shot: dict[str, Any], catalog: list[dict[str, Any]]) -> dict[str, Any] | None:
    return resolve(catalog, render_template(doc, shot, catalog))


def rules_in_use(doc: dict[str, Any], catalog: list[dict[str, Any]], rules: dict[str, str]) -> dict[str, str]:
    """The user's prompt rules of the templates this production makes its shots and media with (a remake's editing templates only in a remake)."""
    if not rules:
        return {}
    remake = doc["brief"].get("kind") == "remake"
    names = [*(template for role, template in effective(doc, catalog).items() if remake or role not in REMAKE_ROLES), *(entry_name(entry) for shot in doc["shots"] if (entry := shot_entry(doc, shot, catalog)))]
    return {name: rules[name] for name in dict.fromkeys(names) if rules.get(name) and (remake or name.partition("/")[0] not in EDIT_TASKS)}


def advice(doc: dict[str, Any], catalog: list[dict[str, Any]], any_length: bool = False, rules: dict[str, str] | None = None) -> dict[str, Any]:
    """What the director should choose for this production's shots and media, with the user's prompt rules of the templates it uses."""
    picks, user = effective(doc, catalog), chosen(doc, catalog)
    if doc["brief"].get("kind") != "remake":  # the editing templates are a remake's: nothing about them in any other production
        user = {role: template for role, template in user.items() if role not in REMAKE_ROLES}
    lip, with_cast = picks.get("cast_shots_lip_synced"), lip_synced_with_cast(picks, catalog)
    result = {"rule": RULE, "cast_with_pictures": cast_with_pictures(doc)}
    result.update({role: picks[role] for role in ("cast_shots", "shots_without_cast") if role in picks})
    if with_cast or lip:
        result["cast_shots_lip_synced"] = with_cast or lip
    if lip and with_cast and lip != with_cast:  # Video With Speech's template does not take the cast's pictures
        result["lip_synced_without_cast"] = lip
        result["lip_sync"] = ("cast_shots_lip_synced is a reference template: give a singing shot its song slice as audio_guide (render gives a "
                              "speaking shot its line), and render makes the template follow it as a kept soundtrack.")
    if "image_edits" in picks:  # a master in the production's look made from the member's own pictures (or from a master, for a look)
        result["masters_from_pictures"] = picks["image_edits"]
    if doc["brief"].get("kind") == "story":  # picture-book pages are stills: the cast's go through the image editing template
        result.update({key: picks[role] for key, role in (("pages", "images"), ("pages_with_cast", "image_edits")) if role in picks})
    if doc["brief"].get("kind") == "remake":  # every shot changes the source: the two editing templates, the painter of frames whose people are replaced, and the image editor for the rest
        result = {"rule": "Each shot takes the template of what changes in it: people_edits for people or characters, scene_edits for objects, setting, weather or light. Read its input guidance with wangp_templates first. "
                          "paint_frame paints a frame whose people are replaced with frame_painter, any other frame and the character sheets with image_edits.",
                  **{role: picks[role] for role in ("people_edits", "scene_edits", "frame_painter", "image_edits") if role in picks}}
    if user:
        result["user_choices"] = user
        result["user_rule"] = "user_choices are the user's picks for these kinds of shots and media: use them, never another template for the same kind."
    if doc["brief"].get("kind") == "music_video" and doc["brief"].get("song") and "cast_shots_lip_synced" in result:
        result["song"] = "Give each lip-synced shot its exact slice of the song as driving audio."
    voiced = bool(doc["brief"].get("voices_from_model")) and not cut_on_the_song(doc) and voicing_template(doc, catalog, False) is not None
    if voiced:  # the user's choice: the video model says the lines, with no recording for its lips to follow
        for key in ("cast_shots_lip_synced", "lip_synced_without_cast", "lip_sync"):
            result.pop(key, None)
        result.update({role: template for role, shown in (("cast_shots", True), ("shots_without_cast", False)) if role not in user and (template := voicing_template(doc, catalog, shown))})
        result["spoken_lines"] = ("The user chose that the video model says the lines (the brief's Voices). Write them in the shots' dialogue as usual and do not call speak: render writes them into the prompt. "
                                  "Leave their words and any lip-sync wording out of the prompt, quote nobody there (the model says what a prompt quotes) and name who speaks. Give a shot about 0.4 s a word plus a second: with more time, the model adds words of its own. A shot with lines takes a template that can say them: "
                                  + ", ".join(entry_name(entry) for entry in catalog if entry["task"] in VIDEO_TASKS and speaks_its_lines(entry)) + ".")
    speaking_exception = "" if voiced else " A speaking shot is the exception, as it ends after its line."
    shortest = {template: entry["shortest_s"] for key in ("cast_shots", "shots_without_cast", "cast_shots_lip_synced", "lip_synced_without_cast")
                if (template := result.get(key)) and (entry := resolve(catalog, template)) and entry["shortest_s"] >= 1}
    if shortest and cut_on_the_song(doc):
        result["shot_length"] = ("The song decides the cuts, on its bars and lines, so a shot can be shorter than its model's shortest take (shortest_take_s): it plays the start of the take. "
                                 "A lip-synced shot only loses the silence after its slice; give any other shot an action that fits its length.")
        result["shortest_take_s"] = shortest
    elif shortest and any_length:
        result["shot_length"] = ("The user lets you pick any shot length. A template's model makes no take shorter than these seconds, and a shot plays the start of its take: "
                                 "under them, write an action that fits the shot, or its end is lost.")
        result["shortest_take_s"] = shortest
    elif shortest:
        result["shot_length"] = ("A shot lasts one of its template's take_lengths_s, the only lengths its model makes (others are moved to the nearest): shorter, the end of its action would be lost."
                                 f"{speaking_exception} Count your shots from this: a faster pace takes fewer words per shot, not shorter shots.")
        result["take_lengths_s"] = {template: take_lengths(resolve(catalog, template)) for template in shortest}
    if wanted := model.shot_range_words(doc):
        result["shot_length_range"] = (f"The user wants video shots of {wanted}: plan them so, whatever the pacing. " + ("Cut on the song's bars inside this range, as far as the song allows."
                                       if cut_on_the_song(doc) else speaking_exception.strip()))
        if "take_lengths_s" in result:
            result["take_lengths_s"] = {template: take_lengths_in_range(resolve(catalog, template), *model.shot_range(doc)) for template in shortest}
    if used := rules_in_use(doc, catalog, rules or {}):
        result.update(user_prompt_rules=used, user_prompt_rules_note=PROMPT_RULES_NOTE)
    return result


def places_missing(doc: dict[str, Any], catalog: list[dict[str, Any]]) -> list[str]:
    """Video shots that happen in no place of the cast: words in a prompt give a different set each time, only a picture keeps it."""
    videos = [shot for shot in doc["shots"] if shot.get("included", True) and (entry := resolve(catalog, shot["generation"].get("template"))) and entry["task"] in VIDEO_TASKS]
    places = {member["id"] for member in doc["cast"] if model.is_place(member) and (member.get("master") or member.get("images"))}
    if len(videos) < 3:
        return []
    if not places:
        return [f"The cast has no place with a picture, so each of the {len(videos)} shots will invent its own set. Unless every shot happens somewhere else, add each recurring location as a cast member with role \"place\" and a picture of it empty, and list it in the cast of the shots there."]
    without = [shot["id"] for shot in videos if not places & set(shot.get("cast") or [])]
    return [f"Shots {', '.join(without)} list no place in their cast, so they invent their own set: list the place they happen in." + (" A template that takes no reference images cannot hold it." if without else "")] if without else []


@dataclass(frozen=True)
class CastPhoto:
    member: dict[str, Any]
    path: str
    purpose: str = ""
    same_as: int | None = None


_PROFILE = re.compile(r"\b(?:(left|right)[ -](?:side[ -])?profile|profile (?:from|on) (?:the |his |her |their )?(left|right))\b", re.I)
_REAR = re.compile(r"\b(?:rear view|back view|back of (?:the |his |her |their )?head|(?:shot|view|camera) from behind)\b", re.I)
_WIDE = re.compile(r"\b(?:wide(?: shot| framing)?|full[ -]body|long shot)\b", re.I)
_MEDIUM = re.compile(r"\bmedium(?: shot| framing)\b", re.I)
_CLOSE = re.compile(r"\b(?:close[ -]?up|headshot|tight (?:shot|framing)|face detail)\b", re.I)
_NONFACE_CLOSE = re.compile(r"^\s+(?:on|of)\s+[^,.;:]{0,50}\b(?:hands?|fingers?|feet|shoes?|sleeves?|props?|objects?|phones?|cash|money)\b", re.I)


def _photo_purpose(shot: dict[str, Any]) -> tuple[str | None, bool]:
    prompt = model.shot_prompt(shot)
    # In a structured prompt, look at the actual shot description before considering its reference definitions.
    description = re.split(r"\bdetailed_description\s*:", prompt, maxsplit=1, flags=re.I)
    prompt = re.split(r"\boverall_soundscape\s*:", description[-1], maxsplit=1, flags=re.I)[0]
    if len(description) == 1 and re.match(r"\s*subject_definitions\s*:", prompt, re.I):
        prompt = ""  # a reference description alone does not tell us where the camera is
    for text in (shot.get("camera"), shot.get("intent"), shot.get("title"), prompt):
        if not text:
            continue
        if match := _PROFILE.search(text):
            return f"{match[1] or match[2]}_profile".lower(), False
        if _REAR.search(text):
            return "back_head", bool(_WIDE.search(text) or _MEDIUM.search(text))
        if close := _CLOSE.search(text):
            return ("full_body", False) if _NONFACE_CLOSE.search(text[close.end():]) else ("front_face", True)
        if _WIDE.search(text) or _MEDIUM.search(text):
            return "full_body", False
    return None, False


def _scheduler_model_def(entry: dict[str, Any]) -> dict[str, Any]:
    """Minimal model_def view for WanGP's native frame_scheduler helpers."""
    minimum, step, fps = entry["take_frames"]
    defaults = dict(entry.get("sliding_window_defaults") or {})
    if entry.get("longest_frames") and "window_default" not in defaults:
        defaults["window_default"] = entry["longest_frames"]
    if entry.get("window_max") and "window_max" not in defaults:
        defaults["window_max"] = entry["window_max"]
    if entry.get("overlap") and "overlap_default" not in defaults:
        defaults["overlap_default"] = entry["overlap"]
    return {
        "fps": fps,
        "frames_minimum": minimum,
        "frames_steps": step,
        "latent_size": entry.get("latent_size") or step,
        "frames_offset": entry.get("reference_frame_offset", 1),
        "sliding_window": bool(entry.get("sliding_window", bool(entry.get("longest_frames")))),
        "sliding_window_defaults": defaults,
        "image_end_frame_position": bool(entry.get("image_end_frame_position", False)),
        "frame_scheduler_output_policy": entry.get("frame_scheduler_output_policy"),
    }


def continuation_overlap(entry: dict[str, Any], settings: dict[str, Any]) -> int:
    """The overlap frames a continuing shot shares with the shot before it, resolved on its model's scheduler grid."""
    raw = settings.get("sliding_window_overlap")
    requested = int(raw if raw not in (None, "", 0) else (entry.get("overlap") or 0))
    if requested <= 0 or not entry.get("take_frames"):
        return requested
    from shared.utils.frame_scheduler import generation_window_sizes

    model_def = _scheduler_model_def(entry)
    defaults = model_def["sliding_window_defaults"]
    _, overlap, _ = generation_window_sizes(model_def, 0, requested, 0)
    if defaults.get("overlap_max") is not None:
        overlap = min(overlap, int(defaults["overlap_max"]))
    return int(overlap)


def continuation_video_length(doc: dict[str, Any], shot: dict[str, Any], entry: dict[str, Any]) -> int:
    """The frame count render preparation asks WanGP for when continuing the previous shot."""
    first, step, fps = entry["take_frames"]
    length = math.ceil(model.take_length(doc, shot) * fps) + 1
    return max(first, first + -(-max(0, length - first) // step) * step)


def _can_pair_photos(entry: dict[str, Any], shot: dict[str, Any], settings: dict[str, Any], mode: str,
                     *, doc: dict[str, Any] | None = None, allow_continues: bool = False, pinned: bool = False) -> bool:
    """Extra numbered photos require a stable picture order and an image-only reference budget."""
    continuing = bool(shot.get("continues"))
    if (not entry.get("reference_picture_tag") or mode != "I"
            or (continuing and (not allow_continues or "V" not in str(entry.get("frames") or "")))
            or (not pinned and (any(shot.get(key) for key in ("start_from", "end_on"))
                               or any(settings.get(key) for key in ("image_start", "image_end", "video_guide", "video_guide2", "video_guide3"))))
            or settings.get("frames_positions")
            or (settings.get("video_source") and not continuing)):
        return False
    from shared.api import apply_video_length_duration
    from shared.utils.frame_scheduler import default_generation_windows, fit_video_length, floor_frame_count, generation_window_sizes, has_slash_commands
    from shared.utils.prompt_parser import normalize_multi_prompts_mode, split_prompt_units

    prompt_mode = normalize_multi_prompts_mode(settings.get("multi_prompts_gen_type", entry.get("reference_prompt_mode")), "FG")
    units = split_prompt_units(str(settings.get("prompt") or ""), prompt_mode)
    if len(units) > 1 or has_slash_commands(units):
        return False

    try:
        minimum, step, fps = entry["take_frames"]
        offset = entry.get("reference_frame_offset", 1)
        window = int(settings.get("sliding_window_size") or entry["longest_frames"])
        window = min(window, int(entry.get("window_max") or window))
        if continuing:
            shared = continuation_overlap(entry, settings)
            if shared <= 0:
                return False
            model_def = _scheduler_model_def(entry)
            discard = int(settings.get("sliding_window_discard_last_frames") or 0)
            window_size, overlap, discard = generation_window_sizes(model_def, window, shared, discard)
            if window_size <= model_def["latent_size"] or overlap <= 0:
                return False
            if doc is not None:
                length = fit_video_length(continuation_video_length(doc, shot, entry), minimum, step, offset)
            elif settings.get("video_source") and settings.get("video_length") is not None:
                length = fit_video_length(int(settings["video_length"]), minimum, step, offset)
            else:
                return False
            if not model_def["sliding_window"]:
                return length <= window_size
            windows = default_generation_windows(
                model_def,
                total_frames=length,
                window_size=window_size,
                overlap=overlap,
                discard=discard,
                available_overlap=shared,
                has_source=True,
                output_frame_policy=model_def.get("frame_scheduler_output_policy"),
            )
            return len(windows) == 1
        window_size = floor_frame_count(window, minimum, step, offset)
        if settings.get("duration_seconds") is not None:
            settings = {**settings, "video_length": f"{settings['duration_seconds']}s"}
        settings = dict(settings)
        apply_video_length_duration(settings, {"fps": fps, "frames_minimum": minimum, "frames_steps": step, "frames_offset": offset})
        length = fit_video_length(int(settings["video_length"]), minimum, step, offset)
        return length <= window_size
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def cast_reference_plan(doc: dict[str, Any], shot: dict[str, Any], entry: dict[str, Any] | None) -> list[CastPhoto]:
    """The auto-filled reference list, in submission order. An explicit list takes precedence."""
    settings = (shot["generation"].get("settings") or {})
    if not entry or not entry["refs"] or entry["task"] in EDIT_TASKS or settings.get("image_refs"):
        return []
    # When a video shot already anchors its opening and/or closing frame on a real scene picture
    # and the model does not strictly require separate reference images, skip auto-attaching plain
    # studio cast cutouts: they clash with the anchored scene and shift <Picture N> numbering.
    has_frame_anchor = bool(settings.get("image_start") or shot.get("start_from") or settings.get("image_end") or shot.get("end_on"))
    if entry["task"] in VIDEO_TASKS and has_frame_anchor and not entry.get("requires_image_refs"):
        return []
    shown = model.pictured_cast(doc, shot)
    legacy = [CastPhoto(member, path) for member, path in shown]
    mode = str(settings.get("video_prompt_type", entry.get("reference_video_mode")) or "")
    if (entry["task"] not in VIDEO_TASKS or shot.get("source_range") or doc["brief"].get("kind") == "remake"
            or "F" in mode or "K" in mode or settings.get("model_type") not in (None, entry.get("model_type"))
            or not any(member.get("photo_roles") for member, _ in shown)):
        return legacy

    want, add_body = _photo_purpose(shot)
    primary, extras = [], []
    for member, default in shown:
        if look := model.look_for(member, shot):
            primary.append(CastPhoto(member, default, look.get("name") or "Assigned look"))
            continue
        labels = member.get("photo_roles") or {}
        by_role = {}
        for path in member.get("images") or []:
            if role := labels.get(path):
                by_role.setdefault(role, path)
        path = by_role.get(want, default)
        primary.append(CastPhoto(member, path, model.CAST_PHOTO_ROLES.get(labels.get(path), "")))
        if add_body and path == by_role.get(want) and (body := by_role.get("full_body")) and body != path:
            extras.append(CastPhoto(member, body, model.CAST_PHOTO_ROLES["full_body"], len(primary)))
    limit = entry.get("reference_image_limit")
    if not extras or not limit or len(primary) >= limit or not _can_pair_photos(
        entry, shot, {**settings, **planned_length(doc, shot, entry)}, mode
    ):
        return primary
    seen = {photo.path for photo in primary}
    for photo in extras:
        if len(primary) >= limit:
            break
        if photo.path not in seen:
            primary.append(photo)
            seen.add(photo.path)
    return primary


def _reference_key(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


def pinned_cast_photos(doc, shot, entry, settings):
    pins = shot.get("cast_photo_pins")
    if not pins:
        return []
    label = (entry or {}).get("label") or (entry or {}).get("name") or "the selected template"
    if (not entry or not entry["refs"] or entry["task"] not in VIDEO_TASKS or shot.get("source_range")
            or not entry.get("reference_picture_tag") or settings.get("model_type") not in (None, entry.get("model_type"))):
        raise ValueError(f"{shot['id']}: {label} cannot use numbered pinned photos. Choose an image-reference video template.")
    mode = str(settings.get("video_prompt_type", entry.get("reference_video_mode")) or "")
    if any(flag in mode for flag in "FK") or settings.get("frames_positions"):
        raise ValueError(f"{shot['id']}: pinned photos need ordinary image references. Turn off frame injection or reference-based sizing, or choose a compatible template.")
    if not _can_pair_photos(entry, shot, settings, "I", doc=doc, allow_continues=True, pinned=True):
        raise ValueError(f"{shot['id']}: pinned photo numbering needs one render window and one prompt. Use a supported continuation mode, shorten the shot or split it into clips.")
    members = {member["id"]: member for member in doc["cast"] if member["id"] in shot["cast"]}
    if not isinstance(pins, dict) or not set(pins) <= members.keys():
        raise ValueError(f"{shot['id']}: a pinned cast member is no longer in this shot. Restore the member or update the pins.")
    photos, seen = [], {}
    for member_id, member in members.items():
        if member_id not in pins:
            continue
        paths = pins[member_id]
        images = member.get("images") or []
        if not isinstance(paths, list) or not paths or any(path not in images for path in paths):
            raise ValueError(f"Update the pinned photos for {member['name']}: a selected photo is no longer on their cast card.")
        for path in images:
            if path not in paths:
                continue
            key = _reference_key(path)
            if key in seen:
                if seen[key] != member_id:
                    raise ValueError(f"{shot['id']}: the same photo is pinned to two cast members. Keep one assignment or choose a different photo.")
                continue
            seen[key] = member_id
            photos.append(CastPhoto(member, path))

    # A pin replaces the automatically selected or saved photos of its own cast member.
    # Keep explicit scene references and the normal primary photo of unpinned cast.
    saved = shot["generation"]["settings"].get("image_refs")
    original = [saved] if isinstance(saved, str) else (saved or [])
    owners = {}
    for member in members.values():
        for path in [member.get("master"), *member.get("images", []), *(look.get("master") for look in member.get("looks") or [])]:
            if path:
                owners.setdefault(_reference_key(path), member)
    explicit = [CastPhoto(owners.get(_reference_key(path), {}), path) for path in original if isinstance(path, str) and path]
    automatic = [] if explicit else cast_reference_plan(doc, shot, entry)
    for photo in explicit + automatic:
        key = _reference_key(photo.path)
        if key in seen or photo.member.get("id") in pins or photo.same_as is not None:
            continue
        seen[key] = photo.member.get("id")
        photos.append(photo)

    limit = entry.get("reference_image_limit")
    if not limit or len(photos) > limit:
        raise ValueError(f"{shot['id']}: {label} cannot use all {len(photos)} reference images with these pins "
                         f"(model limit: {limit if limit else 'undeclared'}). Remove an extra reference or choose a compatible template.")
    return photos


def bind_cast_references(doc, shot, entry, settings, *, path_for=str):
    """Apply the same ordered references and picture labels used by Board and Director."""
    pinned = bool(shot.get("cast_photo_pins"))
    photos = pinned_cast_photos(doc, shot, entry, settings) if pinned else (
        [] if settings.get("image_refs") else cast_reference_plan(doc, shot, entry))
    if not photos:
        return []
    settings["image_refs"] = [path_for(photo.path) for photo in photos]
    if pinned:
        mode = str(settings.get("video_prompt_type", entry.get("reference_video_mode")) or "")
        settings["video_prompt_type"] = mode if "I" in mode else mode + "I"
    if isinstance(prompt := settings.get("prompt"), str):
        has_start = bool(shot.get("continues") or shot.get("start_from") or settings.get("image_start"))
        has_end = bool(shot.get("end_on") or settings.get("image_end"))
        previous = shot["generation"]["settings"].get("image_refs")
        previous = [previous] if isinstance(previous, str) else (previous or [])
        settings["prompt"] = with_cast_photo_bindings(prompt, photos, entry, pinned=pinned,
                                                       start_index=1 + has_start + has_end, previous_refs=previous)
    return photos


def with_cast_photo_bindings(prompt: str, photos: list[CastPhoto], entry: dict[str, Any], *, pinned=False, start_index: int = 1, previous_refs=()) -> str:
    """Keep existing picture numbers and identify an appended picture as the same person."""
    tag = entry.get("reference_picture_tag")
    if not tag or not prompt:
        return prompt
    if pinned:
        numbered = {_reference_key(photo.path): index for index, photo in enumerate(photos, start=start_index)}

        def renumber(match):
            index = int(match[1])
            if 0 < index < start_index:
                return match[0]  # Start/continuation and end frames keep their native positions.
            old = index - start_index
            path = previous_refs[old] if 0 <= old < len(previous_refs) else None
            updated = numbered.get(_reference_key(path)) if isinstance(path, str) and path else None
            return tag.format(index=updated) if updated is not None else "the assigned reference"

        prompt = re.sub(re.escape(tag.format(index=0)).replace("0", r"(\d+)"), renumber, prompt, flags=re.I)
    bindings = [
        f"{tag.format(index=photo.same_as)} and {tag.format(index=index)} show the same person, "
        f"{photo.member.get('name') or photo.member['id']}. {tag.format(index=index)} shows their outfit and build."
        for index, photo in enumerate(photos, start=start_index) if photo.same_as is not None
    ]
    if pinned:
        bindings = [f"{tag.format(index=index)} shows {photo.member.get('name') or photo.member['id']}."
                    for index, photo in enumerate(photos, start=start_index) if photo.member]
    if not bindings:
        return prompt
    description = " ".join(bindings)
    if re.match(r"\s*subject_definitions\s*:", prompt, re.I) and (summary := re.search(r"\bsummary\s*:", prompt, re.I)):
        before = prompt[:summary.start()]
        prefix = before.rstrip()
        # Preserve prompt boundaries: a blank line can start another generation window.
        return f"{prefix} {description}{before[len(prefix):] or ' '}{prompt[summary.start():]}"
    return f"{prompt.rstrip()} {description}"


def reference_warnings(doc: dict[str, Any], catalog: list[dict[str, Any]], shot_ids: list[str] | None = None) -> list[str]:
    """Find saved lists that override automatic cast pictures and leave one out."""
    missing = {}
    normalize = lambda path: os.path.normcase(os.path.normpath(path))
    for shot in doc["shots"]:
        if shot.get("locked") or not shot.get("included", True) or shot.get("source_range") or (shot_ids is not None and shot["id"] not in shot_ids):
            continue
        generation = shot["generation"]
        explicit = (generation.get("settings") or {}).get("image_refs")
        if not explicit:
            continue
        entry = resolve(catalog, generation.get("template"))
        if not entry or not entry["refs"] or entry["task"] in EDIT_TASKS:
            continue
        refs = {normalize(path) for path in (explicit if isinstance(explicit, list) else [explicit]) if isinstance(path, str)}
        absent = []
        for member, picture in model.pictured_cast(doc, shot):
            alternatives = () if model.look_for(member, shot) else member.get("images") or ()
            if not refs.intersection(normalize(path) for path in (picture, *alternatives)):
                absent.append(member["name"])
        if absent:
            missing.setdefault(tuple(absent), []).append(shot["id"])
    return [
        f"{', '.join(ids)}: saved image_refs omit the planned pictures for {', '.join(names)}. "
        "Update the saved references or clear image_refs to use the cast's pictures for each shot."
        for names, ids in missing.items()
    ]


def lint(doc: dict[str, Any], catalog: list[dict[str, Any]], shot_ids: list[str] | None = None) -> list[str]:
    """Warnings for shots showing a cast member with pictures whose template takes no reference images, and for shots on another
    template than the one the user picked for their kind."""
    pictured = set(cast_with_pictures(doc))
    picks, user = effective(doc, catalog), chosen(doc, catalog)
    warnings = []
    for shot in doc["shots"]:
        if shot_ids is not None and shot["id"] not in shot_ids:
            continue
        if issue := model.audio_guide_issue(shot):
            warnings.append(issue)
        if shot.get("locked"):
            continue
        entry = resolve(catalog, shot["generation"].get("template"))
        if entry is None:
            continue
        shown = pictured & set(shot.get("cast") or [])
        lines, settings = shot.get("dialogue") or [], shot["generation"].get("settings") or {}
        # driven by audio: a lip-sync template, or a reference template that follows a soundtrack when a speaker the shot shows talks
        driven = (entry["audio"] or entry["soundtrack"] and any(line.get("speaker") in (shot.get("cast") or []) for line in lines)) and not model_speaks(doc, shot, entry)
        if shown and not entry["refs"]:  # a still keeps the cast through the image editing template, a moving shot through a video one
            suggestion = lip_synced_with_cast(picks, catalog) if entry["audio"] else picks.get("image_edits") if entry["task"] == "gen_image" else picks.get("cast_shots")
            warnings.append(f"{shot['id']} shows {', '.join(sorted(shown))} but its template {entry_name(entry)} takes no reference images"
                            + (f": use {suggestion} with their pictures as references." if suggestion else "."))
        elif own_audio(shot) and not (entry["audio"] or entry["soundtrack"]):  # the user's audio would be left out
            able = lip_synced_with_cast(picks, catalog) if shown else picks.get("cast_shots_lip_synced")
            warnings.append(f"{shot['id']} follows the user's own audio, but its template {entry_name(entry)} follows no audio" + (f": use {able}." if able else "."))
        elif driven and not settings.get("audio_guide") and not shot.get("audio_slice") and not lines:  # render speaks and joins a shot's lines itself
            warnings.append(f"{shot['id']} is driven by audio but has none: " + ("give its audio_slice and the song as audio_guide." if doc["brief"].get("song")
                            else "write its dialogue (render speaks it) or give an audio_guide."))
        elif (role := role_of(entry)) in user and user[role] != entry_name(entry) and shot.get("updated_by") != "user" \
                and (shown or not resolve(catalog, user[role])["refs"]):  # a pick that needs references does not fit a shot without the cast
            warnings.append(f"{shot['id']} uses {entry_name(entry)} but the user picked {user[role]} for this kind of shot: use it.")
        if entry["task"] in VIDEO_TASKS and shot.get("included", True) and shot.get("updated_by") != "user" and not driven and not cut_on_the_song(doc) and outside_shot_range(doc, float(shot.get("duration_s") or 0.0)):
            warnings.append(f"{shot['id']} lasts {float(shot.get('duration_s') or 0.0):g} s, but the user wants video shots of {model.shot_range_words(doc)}: change its length, or say why it must differ.")
        if doc["brief"].get("voices_from_model") and lines and entry["task"] in VIDEO_TASKS and not speaks_its_lines(entry) and not cut_on_the_song(doc) and not shot.get("audio_slice") and not settings.get("audio_guide") \
                and (able := voicing_template(doc, catalog, bool(shown))):
            warnings.append(f"{shot['id']} has lines and the user wants the video model to say them, but {entry_name(entry)} cannot: use {able}.")
        if model_speaks(doc, shot, entry) and lines and shot.get("updated_by") != "user":
            words, duration = sum(len(line["line"].split()) for line in lines), float(shot.get("duration_s") or 0.0)
            if duration - words * WORD_S > SPARE_S and duration > entry["shortest_s"] + 0.1 and not any(model.shot_range(doc)):
                warnings.append(f"{shot['id']} gives {words} words {duration:g} s: with time left, its model adds words of its own. Make it about {words * WORD_S + 1:.0f} s, as near as its model's lengths allow, or give it more to say.")
            if model.without_quoted_words(prompt := re.sub(r"<d>.*?</d>", " ", str(settings.get("prompt") or ""), flags=re.S)) != prompt.strip(" ;,"):
                warnings.append(f"{shot['id']}'s prompt quotes words that are not its lines: its model will say them. Describe them instead.")
        if lines and "<d>" in str(settings.get("prompt") or "") and not model_speaks(doc, shot, entry):  # the model would speak in a voice of its own, not the speaker's sample
            warnings.append(f"{shot['id']} writes its spoken words in the prompt (<d>): the model voices them itself, in a voice of its own. "
                            "Speak the lines with `speak` and leave their words out of the prompt: render drives the lips with the recordings.")
    return warnings + reference_warnings(doc, catalog, shot_ids)


def script_warnings(doc: dict[str, Any]) -> list[str]:
    """For a plan being written: what it loses or adds to the user's script. Not in lint, which every read of the production shows: a line cut on the user's request stays cut. The song's words have their own check."""
    if not doc["shots"] or cut_on_the_song(doc):
        return []
    missing, added = model.script_differences(doc)
    listed = lambda lines: " | ".join(lines[:6]) + (f" | and {len(lines) - 6} more" if len(lines) > 6 else "")
    return [*([f"No shot says these lines of the user's script yet, word for word: {listed(missing)}. Give them to the shots that should say them, exactly as written, unless the user asked to change them."] if missing else []),
            *([f"These lines are not in the user's script: {listed(added)}. Use the script's words, unless the user asked for this line."] if added else [])]


def template_for(doc: dict[str, Any], shot: dict[str, Any], catalog: list[dict[str, Any]]) -> str | None:
    """The template of a shot that names none, from the brief's Models and what the shot shows and says."""
    picks = effective(doc, catalog)
    shown = set(cast_with_pictures(doc)) & set(shot.get("cast") or [])
    if doc["brief"]["kind"] == "story":
        return picks.get("image_edits" if shown else "images")
    if own_audio(shot):  # the user's audio: a template that follows it
        return (lip_synced_with_cast(picks, catalog) if shown else None) or picks.get("cast_shots_lip_synced")
    if doc["brief"].get("voices_from_model") and shot.get("dialogue") and not shot.get("audio_slice") and not cut_on_the_song(doc) and (template := voicing_template(doc, catalog, bool(shown))):
        return template
    if shot.get("audio_slice") or shot.get("dialogue") and not model.on_the_song(doc):
        return (lip_synced_with_cast(picks, catalog) if shown else None) or picks.get("cast_shots_lip_synced")
    return picks.get("cast_shots" if shown else "shots_without_cast")
