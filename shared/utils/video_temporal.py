# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Temporal rules for WanGP's standard video guide preprocessing."""

from .video_decode import read_frame_count


def guide_read_range(model_def, reference, fps, guide_start, window_start, guide_end):
    if reference:
        limit = round(model_def["reference_video_max_frames"] * fps / model_def["fps"])
        return 0, limit
    start = window_start if model_def.get("extract_guide_from_window_start") else guide_start
    extra = model_def.get("extra_control_frames", 0)
    return start - (extra if guide_start >= extra else 0), guide_end


def guide_frame_count(count, target, step, offset, *, pad=False, role=None, lookback=0, minimum=1, maximum=None):
    if pad:
        return max(count, target)
    if count == 0:
        return 0
    lower = max(0, (count - offset) // step * step + offset) if count >= offset else 0
    if count == lower:
        return count
    if role is None:
        return lower if lower else count
    # Some models read extra history before each control slice. Keep the native
    # full-window conditioning length when only that lookback overflows the grid.
    if lookback and lower == target and count - lower <= lookback:
        return lower
    upper = lower + step if lower else max(1, offset or step)
    alternatives = " or ".join(str(n) for n in (lower, upper) if n >= minimum and (maximum is None or n <= maximum))
    compatible = f"a compatible count such as {alternatives}" if alternatives else "a clip on its conditioning frame grid"
    raise ValueError(f"{role} supplies {count} frames after timeline alignment. "
                     f"This mode requires {compatible}. "
                     "Use a compatible clip or a different input mode to keep the requested output duration.")


def validate_control_join(path, fps, source_frames, role="Control video"):
    if not read_frame_count(path, fps, start_frame=source_frames, max_frames=1):
        raise ValueError(f"{role} ends before the continuation begins at frame {source_frames + 1}. "
                         "Clear the control video and its mode to continue with the source alone, supply a control video that extends past the join, "
                         "or select start-at-new-window alignment if the guide is intended to start there.")


def validate_guide_windows(model_def, guides, mask, windows, fps, *, source_frames, has_start_image, flags):
    """Check the same slices, overlap and conditioning grid used by preprocessing."""
    step = model_def.get("latent_size", model_def.get("frames_steps", 4))
    offset = model_def.get("frames_offset", 1)
    reference = "-" in flags
    pad = not reference and model_def.get("pad_guide_video", False)
    trim = (model_def.get("control_video_trim", False) or "|" in flags) and not model_def.get("control_video_trim_disabled", False)
    report = []
    if reference:
        _, limit = guide_read_range(model_def, True, fps, 0, 0, 0)
        counts = {}
        for key, path in guides.items():
            count = read_frame_count(path, fps)
            minimum = model_def.get("reference_video_min_seconds", 0) * fps
            if not count or count < minimum or count > limit:
                raise ValueError(f"{key} (reference video) has {count} frames at {fps:g} FPS. "
                                 f"Choose a reference of {max(1, round(minimum))}–{limit} frames or select compatible excerpts if supported.")
            counts[key] = guide_frame_count(count, limit, step, offset, role=f"{key} (reference video)", minimum=minimum, maximum=limit)
        total_limit = model_def.get("reference_video_total_limit")
        budget = total_limit(fps) if total_limit is not None else None
        if budget is not None and sum(counts.values()) > budget:
            raise ValueError(f"Reference videos supply {sum(counts.values())} frames across all clips. "
                             f"This mode can use {budget} in total. Choose shorter references or fewer clips.")
        return {"reference_frames": counts}

    timeline = source_frames or int(has_start_image and not windows[0].get("new_shot"))
    shift = timeline if "T" in flags and source_frames else 0
    for index, window in enumerate(windows, 1):
        overlap = window["overlap_frames"]
        if index == 1 and timeline and not window.get("new_shot"):
            overlap = min(timeline, max(1, overlap))
        start, end = guide_read_range(model_def, False, fps, timeline - shift, timeline - shift - overlap,
                                     timeline - shift - overlap + window["frame_num"])
        prepend = 0 if model_def.get("dont_cat_preguide") or model_def.get("extract_guide_from_window_start") else overlap
        real_start = max(0, start)
        counts = {}
        for key, path in guides.items():
            count = read_frame_count(path, fps, start_frame=real_start, max_frames=end - real_start)
            if index == 1 and source_frames and not shift:
                validate_control_join(path, fps, source_frames, f"{key} (control video)")
            if mask is not None and key == "video_guide" and count:
                if read_frame_count(mask, fps, start_frame=real_start, max_frames=count) < count:
                    raise ValueError(f"video_mask ends before the control frames in window {index}. Supply a mask covering the control video.")
            supplied = count + max(0, -start) if count else 0
            counts[key] = guide_frame_count(supplied + prepend, window["frame_num"], step, offset, pad=pad,
                                            role=f"{key} (control video, window {index})",
                                            lookback=model_def.get("extra_control_frames", 0)) if supplied or pad else prepend
        output = window["output_frames"]
        trimmed = trim and counts["video_guide"] < window["frame_num"]
        if trimmed:
            if "|" not in flags:
                raise ValueError(f"This control-video mode would shorten the requested output in window {index}. "
                                 f"It needs {window['frame_num']} conditioning frames and has {counts['video_guide']}. "
                                 "Use a longer compatible guide or reduce the requested duration.")
            output = max(0, output - (window["frame_num"] - counts["video_guide"]))
        report.append({"overlap_frames": overlap, "guide_frames": counts, "output_frames": output})
        if trimmed:
            break
        timeline += window["output_frames"]
    return {"control_windows": report}
