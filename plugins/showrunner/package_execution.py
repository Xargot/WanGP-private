# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Advance an explicitly approved Director package through the existing WanGP executor."""
from __future__ import annotations

import copy
import random
import threading
import uuid

from . import media, production as model, production_package as plan, templates
from .toolbox import ShowrunnerToolbox, media_entries


class ClipTarget:
    """The native render preparation reads a projected clip cut without editing the Board."""

    def __init__(self, target, doc):
        self.doc = doc
        self.folder = target.folder
        self.resolve = target.resolve

    def snapshot(self):
        return self.doc


def _frame_paths(value):
    if isinstance(value, str) and value:
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _frame_paths(item)


class ProductionPackages:
    def __init__(self, showrunner):
        self.showrunner = showrunner
        self._active = {}

    def _prompt(self, target, doc, shot_id):
        shot = model.find(doc["shots"], shot_id, "shot")
        catalog = self.showrunner.catalog(doc)
        preview = plan.prompt_preview(doc, shot, catalog)
        if preview["compiled"] and shot.get("cast_photo_pins"):
            entry = templates.shot_entry(doc, shot, catalog)
            settings = {**shot["generation"]["settings"], **templates.planned_length(doc, shot, entry), "prompt": preview["compiled"]}
            try:
                templates.bind_cast_references(doc, shot, entry, settings)
                if missing := [path for path in settings["image_refs"] if not self._asset_key(target, path)]:
                    raise ValueError("Restore the required reference photos: " + ", ".join(missing))
            except ValueError as error:
                preview["blocking"].append({"kind": "pinned_references", "message": str(error)})
            else:
                preview.update(reference_prompt=settings["prompt"], image_refs=settings["image_refs"])
        return preview

    def prompt(self, production, shot):
        target = self.showrunner.store.get(production)
        return self._prompt(target, target.snapshot(), shot)

    def prompt_op(self, preview, token=None):
        if token is not None and preview["token"] != token:
            raise model.OperationError("The prompt preview is stale. Preview it again.")
        if preview["blocking"]:
            raise model.OperationError(preview["blocking"][0]["message"])
        if preview["locked"] or not preview["compiled"]:
            raise model.OperationError("Unlock the shot and supply direction before applying its prompt.")
        return {"op": "director_apply_prompt", "shot": preview["shot"], "source": preview["source"],
                "previous": preview["current"], "prompt": preview["compiled"]}

    def apply_prompt(self, production, shot, token):
        target = self.showrunner.store.get(production)
        with target.lock:
            target.apply([self.prompt_op(self._prompt(target, target.snapshot(), shot), token)], by="user")
            return target.snapshot()

    def _asset_key(self, target, value):
        path = target.resolve(value)
        try:
            return media.cache_key(path) if path and path.is_file() else None
        except OSError:
            return None

    def _plan(self, target, doc, shots=None):
        catalog = self.showrunner.catalog(doc)
        package = plan.build(doc, catalog, shots)
        expand = getattr(self.showrunner.host, "expand_generation", None)
        # Preview may read native presets (the production workspace is created only on Run).
        for step in package["steps"]:
            shot = step["clip"]
            entry = templates.resolve(catalog, step["capabilities"]["template"])
            settings = copy.deepcopy(shot["generation"]["settings"])
            settings.setdefault("resolution", self.showrunner.shot_size(target, doc, shot))
            song = doc["brief"].get("song")
            if song and shot.get("audio_slice") and entry is not None and (entry["audio"] or entry["soundtrack"]):
                guide = settings.get("audio_guide")
                if not guide or model.is_stale_song_guide(doc, guide, resolve=target.resolve):
                    settings["audio_guide"] = song
            photos = templates.bind_cast_references(doc, shot, entry, settings)
            expanded = expand(settings, None) if expand else settings
            bound, _ = self.showrunner.with_cast_loras(doc, shot, entry, expanded)
            plan.check_fps(step["id"], bound, step["fps"])
            if "video_length" in bound:
                bound.pop("duration_seconds", None)
            if not shot.get("continues") and "video_source" not in settings:
                bound.pop("video_source", None)
            step["cast_references"] = [photo.path for photo in photos]
            has_start = bool(settings.get("image_start") or shot.get("start_from"))
            has_end = bool(settings.get("image_end") or shot.get("end_on"))
            wanted_frames = "".join(letter for letter, used in (
                ("S", has_start), ("V", shot.get("continues")), ("E", has_end),
            ) if used)
            if wanted_frames and entry is not None and entry["task"] in templates.VIDEO_TASKS:
                bound["image_prompt_type"] = wanted_frames
            if (entry is not None and entry["task"] in templates.VIDEO_TASKS and (has_start or has_end)
                    and not photos and not settings.get("image_refs") and not entry.get("requires_image_refs")):
                base_vpt = str(bound.get("video_prompt_type", entry.get("reference_video_mode")) or "")
                if any(flag in base_vpt for flag in "IKF"):
                    bound["video_prompt_type"] = "".join(ch for ch in base_vpt if ch not in "IKF")
            step["settings"] = bound
            if entry.get("requires_image_refs") and not (photos or bound.get("image_refs")):
                raise ValueError(f"{step['id']}: the selected template needs a reference image. Attach one or choose another template.")
            creative = plan.prompt_inputs(doc, shot)
            sources = list(step["cast_references"])
            sources.extend(_frame_paths(doc["brief"].get("song") if shot.get("audio_slice") else None))
            for key in model.MEDIA_SETTINGS:
                sources.extend(_frame_paths(bound.get(key)))
            for line in shot.get("dialogue", []):
                sources.extend(_frame_paths(line.get("audio")))
            for member in creative["cast"]:
                sources.extend(_frame_paths([member.get("master"), member.get("images", []), member.get("voice")]))
                for look in member.get("looks") or []:
                    sources.extend(_frame_paths(look.get("master")))
            for item in creative["environments"] + creative["props"]:
                sources.extend(_frame_paths(item.get("references")))
            for slot in (shot.get("previs") or {}).values():
                if isinstance(slot, dict):
                    sources.extend(_frame_paths(slot.get("path")))
            step["assets"] = {path: self._asset_key(target, path) for path in dict.fromkeys(sources)}
            required = step["cast_references"] + [path for key in model.MEDIA_SETTINGS for path in _frame_paths(bound.get(key))]
            if shot.get("audio_slice"):
                required.extend(_frame_paths(doc["brief"].get("song")))
            missing = [path for path in dict.fromkeys(required) if not step["assets"].get(path)]
            if missing:
                raise ValueError(f"{step['id']}: restore the required media before previewing this package: {', '.join(missing)}.")
            step["key"] = plan.fingerprint({key: value for key, value in step.items() if key != "key"})
        for sid, receipt in package["upstream"].items():
            source = model.find(doc["shots"], sid, "shot")
            take = model.chosen_take(source)
            asset = self._asset_key(target, take["path"])
            if not asset:
                raise ValueError(f"{sid}: restore its accepted take file or include the shot in the package.")
            package["upstream"][sid] = [receipt, asset]
        package["id"] = plan.fingerprint({key: value for key, value in package.items() if key != "id"})
        return package

    def preview(self, production, shots=None):
        target = self.showrunner.store.get(production)
        return self._plan(target, target.snapshot(), shots)

    @staticmethod
    def _save(target, package, **updates):
        target.apply([{"op": "director_package", "package": package, **updates}], by="system", record=False)

    def approve(self, production, token, shots=None):
        target = self.showrunner.store.get(production)
        with target.lock:
            current = target.snapshot()
            compiled = self._plan(target, current, shots)
            if compiled["id"] != token:
                raise model.OperationError("This package preview is stale. Preview it again before approving.")
            old = current.get("director_package") or {}
            if old.get("state") == "running" or (production in self._active and any(item.get("status") == "rendering" for item in old.get("clips", {}).values())):
                raise model.OperationError("The previous submission must settle or be cancelled before approving a replacement.")
            stale = self._stale(target, current, old, compiled) if old else set()
            keys = {step["id"]: step["key"] for step in compiled["steps"]}
            reusable = {sid: clip for sid, clip in old.get("clips", {}).items()
                        if sid not in stale and clip.get("status") == "accepted" and keys.get(sid) == clip.get("key")}
            ready = {step["shot"] for step in compiled["steps"] if step["id"] in reusable}
            outputs = {}
            for sid, receipt in old.get("outputs", {}).items():
                if sid in ready and all(step["id"] in reusable for step in compiled["steps"] if step["shot"] == sid):
                    shot = model.find(current["shots"], sid, "shot")
                    take = plan.accepted(current, shot)
                    if take and self._receipt(target, shot, take) == receipt["receipt"]:
                        outputs[sid] = receipt
                    else:
                        for step in compiled["steps"]:
                            if step["shot"] == sid:
                                reusable.pop(step["id"], None)
            self._save(target, {"plan": compiled, "approved_by": "user", "state": "approved",
                                "clips": reusable, "outputs": outputs, "message": ""})
        return self.status(production)

    def _receipt(self, target, shot, take):
        return [plan.take_identity(take, shot), self._asset_key(target, take["path"])]

    def _stale(self, target, doc, package, current):
        planned = package["plan"]
        steps = {step["id"]: step for step in current["steps"]} if current else {}
        stale = set()
        affected = set()
        review_changed = planned["review"] != bool(doc["brief"].get("review_before_edit"))
        by_id = {shot["id"]: shot for shot in doc["shots"]}
        changed_sources = set()
        for sid, key in planned["upstream"].items():
            shot = by_id.get(sid)
            take = plan.accepted(doc, shot) if shot else None
            if not take or self._receipt(target, shot, take) != key:
                changed_sources.add(sid)
        for sid, old in package["outputs"].items():
            shot = by_id.get(sid)
            chosen = plan.accepted(doc, shot) if shot else None
            if not chosen or self._receipt(target, shot, chosen) != old["receipt"]:
                changed_sources.add(sid)
        for step in planned["steps"]:
            key = step["id"]
            item = package["clips"].get(key)
            shot = by_id.get(step["shot"])
            edited = review_changed or shot is None or (steps.get(key, {}).get("key") != step["key"] if current else
                     plan.fingerprint(plan.prompt_inputs(doc, shot)) != step["source"] or
                     any(self._asset_key(target, path) != identity for path, identity in step["assets"].items()))
            missing = item and item.get("path") and self._asset_key(target, item["path"]) != item.get("asset_key")
            dependency_changed = any(edge.get("step") in stale or edge.get("shot") in changed_sources | affected
                                     for edge in step["dependencies"])
            if edited or missing or dependency_changed:
                stale.add(key)
                affected.add(step["shot"])
        return stale

    def status(self, production):
        target = self.showrunner.store.get(production)
        doc = target.snapshot()
        package = doc.get("director_package")
        if not package:
            return {"package": None}
        try:
            current = self._plan(target, doc, package["plan"]["shots"])
            stale = self._stale(target, doc, package, current)
            changed = current["id"] != package["plan"]["id"]
            reason = ""
        except (ValueError, KeyError) as error:
            stale, changed, reason = self._stale(target, doc, package, None), True, str(error)
        return {"package": package, "stale": sorted(stale), "changed": changed, "reason": reason}

    def progress(self, production):
        status = self.status(production)
        package = status["package"]
        if not package:
            return {"status": "needs_approval"}
        step, clip = self._next(package)
        return {"package": package["plan"]["id"], "state": package["state"], "changed": status["changed"],
                "stale": status["stale"], "message": package["message"] or status["reason"],
                "next": step["id"] if step and not clip and package["state"] == "running" and not status["changed"]
                and not status["stale"] else None}

    def _approved(self, target, token):
        doc = target.snapshot()
        package = doc.get("director_package")
        if not package or package["approved_by"] != "user" or package["plan"]["id"] != token:
            raise model.OperationError("Approve this package before running it.")
        current = self._plan(target, doc, package["plan"]["shots"])
        if current["id"] != token or self._stale(target, doc, package, current):
            raise model.OperationError("The reviewed settings or their inputs changed. Preview and approve the package again.")
        return doc, package

    def _next(self, package):
        for step in package["plan"]["steps"]:
            clip = package["clips"].get(step["id"], {})
            if clip.get("status") != "accepted":
                return step, clip
        return None, {}

    def run(self, production, token, *, handoff=False, retry=False):
        from .service import _DirectContext
        target = self.showrunner.store.get(production)
        if self.showrunner.director.status(production)["running"]:
            raise model.OperationError("Stop or pause the current Showrunner task before running a package.")
        with target.lock:
            _, package = self._approved(target, token)
            if package["state"] == "running" or production in self._active:
                raise model.OperationError("The package already has a running job.")
            with self.showrunner._render_lock:
                if any(pid == production for pid, _ in self.showrunner._renders):
                    raise model.OperationError("Wait for the current renders before running the package.")
            step, clip = self._next(package)
            if not step:
                return self.status(production)
            if clip.get("status") == "review":
                raise model.OperationError("Review the rendered clip before resuming.")
            if clip.get("status") in ("rendering", "failed", "rejected") and not retry:
                raise model.OperationError("This step was rejected, failed, or interrupted. Confirm a retry before resubmitting.")
            if retry and clip.get("status") in ("rendering", "failed", "rejected"):
                package["clips"].pop(step["id"], None)
            package.update(state="running", executor="deepy" if handoff else "local", message="")
            self._save(target, package)
            if not handoff:
                ctx = _DirectContext(self.showrunner, target)
                self._active[production] = ctx
                threading.Thread(target=self._local_worker, args=(target, token, ctx), daemon=True).start()
        if handoff:
            try:
                self.showrunner.director.start(production, "package", new_version=False, _package_token=token)
            except Exception as error:
                self._pause(target, token, f"Deepy could not start: {error}")
        return self.status(production)

    def handoff_finished(self, production, token):
        target = self.showrunner.store.get(production)
        with target.lock:
            package = target.snapshot().get("director_package")
            if package and package["plan"]["id"] == token and package["state"] == "running":
                self._pause(target, token, "Deepy stopped before finishing the package. Check its last reply before resuming.",
                            settle_rendering=production not in self._active)

    def _local_worker(self, target, token, ctx):
        try:
            with self.showrunner.host.gpu_turn(ctx.cancelled):
                if not ctx.cancelled():
                    self._advance(target, token, ctx, local=True)
        except Exception as error:
            self._pause(target, token, str(error))
        finally:
            with target.lock:
                self._active.pop(target.id, None)

    def step(self, ctx, target, token, step_id):
        with target.lock:
            _, package = self._approved(target, token)
            expected, _ = self._next(package)
            if package["state"] != "running" or package.get("executor") != "deepy" or expected is None or expected["id"] != step_id:
                raise model.OperationError("Run the approved package and use its next step ID.")
            if target.id in self._active:
                raise model.OperationError("The package already has a running job.")
            self._active[target.id] = ctx
        try:
            self._advance(target, token, ctx, local=False)
            return self.progress(target.id)
        finally:
            with target.lock:
                self._active.pop(target.id, None)

    def _pause(self, target, token, message, step_id=None, *, settle_rendering=False):
        with target.lock:
            package = target.snapshot().get("director_package")
            if not package or package["plan"]["id"] != token:
                return
            if step_id and package["clips"].get(step_id, {}).get("status") == "rendering":
                package["clips"][step_id]["status"] = "failed"
            if settle_rendering:
                for clip in package["clips"].values():
                    if clip.get("status") == "rendering":
                        clip["status"] = "failed"
            package.update(state="paused", message=message)
            self._save(target, package)

    def cancel(self, production, token):
        target = self.showrunner.store.get(production)
        with target.lock:
            package = target.snapshot().get("director_package")
            if not package or package["plan"]["id"] != token:
                raise model.OperationError("This package is no longer current.")
            ctx = self._active.get(production)
            if ctx and hasattr(ctx, "cancel"):
                ctx.cancel()
            is_handoff = target.snapshot()["director"].get("task") == "package"
            self._pause(target, token, "Paused by the user.", settle_rendering=ctx is None)
        if is_handoff:
            self.showrunner.director.stop(production)
        return self.status(production)

    def _project(self, doc, package, step):
        projected = copy.deepcopy(doc)
        shot = copy.deepcopy(step["clip"])
        cut = projected["shots"]
        index = next(i for i, item in enumerate(cut) if item["id"] == shot["id"])
        cut[index] = shot
        for edge in step["dependencies"]:
            if source_step := edge.get("step"):
                item = package["clips"].get(source_step)
                if not item or item["status"] != "accepted":
                    raise model.OperationError(f"{step['id']} still needs an accepted {source_step}.")
                take = {**item["facts"], "id": source_step, "path": item["path"], "kind": "video"}
                predecessor = model.normalize_shot({"id": f"{shot['id']}-part", "takes": [take],
                                                    "chosen_take": take["id"], "duration_s": take["duration_s"]})
                cut.insert(index, predecessor)
            else:
                source = model.find(doc["shots"], edge["shot"], "shot")
                if edge["shot"] in package["plan"]["shots"] and edge["shot"] not in package["outputs"]:
                    raise model.OperationError(f"{step['id']} still needs the completed accepted shot {edge['shot']}.")
                take = plan.accepted(doc, source)
                if not take:
                    raise model.OperationError(f"{step['id']} still needs an accepted take of {edge['shot']}.")
        shot["takes"] = []
        shot["chosen_take"] = None
        return projected, shot

    def _prepare(self, target, doc, package, step, ctx):
        projected, shot = self._project(doc, package, step)
        clip_target = ClipTarget(target, projected)
        toolbox = ShowrunnerToolbox(self.showrunner)
        for edge in step["dependencies"]:
            if key := edge.get("promoted"):
                source = model.find(doc["shots"], edge["shot"], "shot")
                frame = toolbox._take_frame(target, source, plan.accepted(doc, source), edge["at"])
                role = edge["role"]
                saved = shot["generation"]["settings"][role]
                shot["generation"]["settings"][role] = [str(frame) if path == key else path for path in saved] if isinstance(saved, list) else str(frame)
        prepared, _ = toolbox._generation_with_loras(ctx, clip_target, shot)
        if shot.get("cast_photo_pins"):
            expected = [ctx.virtualize(str(target.resolve(path))) for path in step["cast_references"]]
            if prepared.get("image_refs") != expected:
                raise model.OperationError(f"{step['id']}: prepared references differ from the approved package. Preview and approve it again.")
        cue = toolbox._slice_song(ctx, clip_target, projected, shot, prepared)
        if not cue and shot.get("audio_part") and prepared.get("audio_guide"):
            start, end = shot["audio_part"]
            guide = ctx.resolve(prepared["audio_guide"])
            end = end if end is not None else media.probe(guide)["duration_s"]
            prepared["audio_guide"] = ctx.virtualize(str(media.audio_slice(guide, start, end, target.folder / "media" / "slices")))
        shared = 0
        if shot.get("continues"):
            entry = templates.shot_entry(projected, shot, self.showrunner.catalog(projected))
            shared = toolbox._continuation(ctx, clip_target, shot, entry, prepared, cue)
        prepared.pop("template", None)
        frozen = copy.deepcopy(step["settings"])
        frozen.pop("template", None)
        if "video_length" in prepared and "duration_seconds" not in prepared:
            frozen.pop("duration_seconds", None)
        if not shot.get("continues") and "video_source" not in prepared:
            frozen.pop("video_source", None)
        expanded = {**frozen, **prepared}
        if isinstance(frozen.get("custom_settings"), dict) and isinstance(prepared.get("custom_settings"), dict):
            expanded["custom_settings"] = {**frozen["custom_settings"], **prepared["custom_settings"]}
        if expanded.get("seed", -1) == -1:
            expanded["seed"] = random.randrange(2 ** 31)
        return expanded, shared

    def _advance(self, target, token, ctx, *, local):
        entry = None
        try:
            with target.lock:
                doc, package = self._approved(target, token)
                entry, clip = self._next(package)
                if not entry or clip or package["state"] != "running" or ctx.cancelled():
                    raise model.OperationError("This step is already reserved or the package is paused.")
                item = {"key": entry["key"], "status": "rendering", "attempt": uuid.uuid4().hex}
                package["clips"][entry["id"]] = item
                self._save(target, package)
            settings, shared = self._prepare(target, doc, package, entry, ctx)
            with target.lock:
                _, current = self._approved(target, token)
                if current["state"] != "running" or ctx.cancelled():
                    raise model.OperationError("Cancelled before submission.")
            if local:
                ctx.shot = entry["shot"]
                workspace = self.showrunner.host.production_workspace(doc["title"], ctx.outputs_dir)
                self.showrunner.host.validate_package_generation(settings, workspace)
                if ctx.cancelled():
                    raise model.OperationError("Cancelled before submission.")
                result = ctx.call("wangp_generate", {"settings": settings})
            else:
                validation = ctx.call("wangp_validate", {"settings": settings})
                if not validation.get("valid") or validation.get("submitted"):
                    raise ValueError(f"WanGP validation refused this clip: {validation.get('diagnostics') or validation.get('error')}")
                arguments = (validation.get("next_call") or {}).get("arguments")
                if not isinstance(arguments, dict) or not arguments.get("validation_id"):
                    raise model.OperationError("WanGP did not return a validated submission receipt.")
                if ctx.cancelled():
                    raise model.OperationError("Cancelled before submission.")
                result = ctx.call("wangp_generate", arguments)
            items = media_entries(result)
            if not items:
                detail = result.get("error") or result.get("errors") or (result.get("result") or {}).get("errors")
                raise ValueError(f"WanGP returned no video for {entry['id']}." + (f" {detail}" if detail else ""))
            result_path = ctx.resolve(items[0]["path"])
            facts = media.probe(result_path)
            frames = entry["last"] - entry["first"]
            fps = entry["fps"]
            if ctx.cancelled():
                raise ValueError("Cancelled while this clip was running.")
            if facts.get("kind") not in (None, "video") or abs(float(facts["fps"]) - fps) > .01:
                raise ValueError("The generated clip does not have the approved frame rate.")
            if round(float(facts["duration_s"]) * fps) < frames + shared:
                raise ValueError("The output is shorter than the approved clip and its overlap.")
            own = media.video_window(result_path, shared, frames, fps, target.folder / "media" / "package" / item["attempt"])
            portable = target.rel(own)
            facts = self.showrunner.take_facts(target, own)
            real_settings = ShowrunnerToolbox._real_paths(ctx, settings)
            stored_settings = target.rel_settings(real_settings)
            inspection = {"outcome": "review", "note": "Take inspection is unavailable in direct execution. Review this clip."}
            if not local:
                try:
                    inspection = ShowrunnerToolbox(self.showrunner)._inspect_take_content(
                        ctx, target, doc, entry["clip"], {**facts, "id": entry["id"], "path": portable, "settings": stored_settings},
                        clip_offset=entry["first"] / entry["fps"])
                except Exception as error:
                    inspection = {"outcome": "review", "note": f"Inspection did not finish: {error}"}
            with target.lock:
                _, saved = self._approved(target, token)
                reservation = saved["clips"].get(entry["id"], {})
                if saved["state"] != "running" or reservation.get("attempt") != item["attempt"] or ctx.cancelled():
                    raise ValueError("This submission is no longer active.")
                reservation.update(path=portable, facts=facts, asset_key=self._asset_key(target, portable),
                                   settings=stored_settings, inspection=inspection, status="review")
                saved.update(state="paused", message=inspection.get("note", "Review the clip."))
                if not saved["plan"]["review"] and inspection.get("outcome") == "pass":
                    try:
                        self._accept(target, saved, entry, by="system")
                    except Exception as error:
                        reservation.update(status="review", accepted_by=None)
                        saved.update(state="paused", message=f"Could not publish the shot take: {error}")
                        self._save(target, saved)
                else:
                    self._save(target, saved)
            return self.status(target.id)
        except Exception as error:
            self._pause(target, token, str(error), entry["id"] if entry else None)
            return self.status(target.id)

    def busy(self, production):
        if production in self._active:
            return True
        try:
            package = self.showrunner.store.get(production).snapshot().get("director_package") or {}
        except KeyError:
            return False
        return package.get("state") == "running"

    def _accept(self, target, package, step, *, by):
        clip = package["clips"][step["id"]]
        clip.update(status="accepted", accepted_by=by)
        sid = step["shot"]
        parts = [item for item in package["plan"]["steps"] if item["shot"] == sid]
        next_step, _ = self._next(package)
        package["state"] = ("running" if by == "system" else "approved") if next_step else "complete"
        package["message"] = ""
        if all(package["clips"].get(part["id"], {}).get("status") == "accepted" for part in parts):
            receipts = [package["clips"][part["id"]] for part in parts]
            paths = [target.resolve(item["path"]) for item in receipts]
            output = paths[0] if len(paths) == 1 else media.join_package_clips(paths, target.folder / "media" / "package")
            doc = target.snapshot()
            shot = model.find(doc["shots"], sid, "shot")
            facts = self.showrunner.take_facts(target, output)
            expected_frames = sum(part["last"] - part["first"] for part in parts)
            if round(float(facts["duration_s"]) * step["fps"]) != expected_frames:
                raise model.OperationError("The combined take does not match the approved frame count.")
            settings = receipts[0]["settings"] if len(parts) == 1 else {
                **shot["generation"]["settings"], "template": step["capabilities"]["template"],
            }
            take = {**facts, "settings": target.rel_settings(settings), "links": model.frame_links(doc, shot),
                    "note": "Director production package " + package["plan"]["id"][:12]}
            self._save(target, package, publish={"shot": sid, "take": take,
                       "asset_key": self._asset_key(target, take["path"]),
                       "user_reviewed": all(item.get("accepted_by") == "user" for item in receipts)})
        else:
            self._save(target, package)

    def review(self, production, token, step_id, accept):
        target = self.showrunner.store.get(production)
        with target.lock:
            _, package = self._approved(target, token)
            step, clip = self._next(package)
            if not step or step["id"] != step_id or clip.get("status") != "review":
                raise model.OperationError("This clip is no longer awaiting review.")
            if accept:
                self._accept(target, package, step, by="user")
            else:
                clip.update(status="rejected", accepted_by=None)
                package.update(state="paused", message="Clip rejected. Confirm a retry when ready.")
                self._save(target, package)
        return self.status(production)
