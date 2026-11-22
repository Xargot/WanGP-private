# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import ast
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from models.minimax_h3.minimax_h3_handler import family_handler
from shared.mcp.preflight import check_video_timing, preflight, validate_declared_settings
from shared.utils import frame_scheduler, prompt_parser, video_continuation, video_temporal
from shared.utils.utils import get_video_real_fps, prepare_video_guide_and_mask
from shared.utils.video_decode import decode_video_frames_ffmpeg, read_frame_count, virtual_own_frames
from shared.utils.virtual_media import padded_virtual_media, strip_virtual_media_suffix


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and FFprobe are needed")
class VideoTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.folder = Path(temporary.name)
        cls.control_model = "minimax_h3_control_pruned"
        cls.reference_model = "minimax_h3_ref2va_pruned"
        cls.models = {model: family_handler.query_model_def(model, {}) for model in (cls.control_model, cls.reference_model)}

        # Reuse the production functions without importing the GPU application.
        path = Path(__file__).resolve().parents[3] / "wgp.py"
        names = {"validate_video_timing", "generation_frame_scheduler", "generation_video_length", "pad_virtual_guide",
                 "get_computed_fps", "get_model_fps", "frame_scheduler_supported", "test_any_sliding_window",
                 "image_prompt_types_allow_t2v"}
        source = [node for node in ast.parse(path.read_bytes()).body if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = {**vars(frame_scheduler), **vars(video_temporal), "math": math, "prompt_parser": prompt_parser,
                     "video_continuation": video_continuation, "virtual_own_frames": virtual_own_frames,
                     "padded_virtual_media": padded_virtual_media, "get_model_def": cls.models.get,
                     "get_base_model_type": lambda name: name, "get_video_real_fps": get_video_real_fps,
                     "strip_virtual_media_suffix": strip_virtual_media_suffix,
                     "has_image_file_extension": lambda _: False, "any_letters": lambda value, flags: bool(set(value) & set(flags))}
        exec(compile(ast.Module(body=source, type_ignores=[]), str(path), "exec"), namespace)
        cls.module = SimpleNamespace(validate_video_timing=namespace["validate_video_timing"],
                                     get_model_custom_settings=lambda model_def: model_def.get("custom_settings", []),
                                     custom_setting_visible=lambda *_: False, server_config={})

    def clip(self, frames, fps=24):
        path = self.folder / f"{frames}-{fps}.mp4"
        if not path.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=32x32:rate={fps}",
                            "-frames:v", str(frames), "-c:v", "libx264", "-threads", "1", str(path)],
                           check=True, stdin=subprocess.DEVNULL, capture_output=True)
        return str(path)

    def settings(self, **changes):
        return {"model_type": self.control_model, "video_prompt_type": "PV", "image_prompt_type": "V",
                "video_source": self.clip(604), "video_guide": self.clip(604), "video_length": 243, "prompt": "Continue",
                "sliding_window_size": 362, "sliding_window_overlap": 18, **changes}

    def session(self):
        return SimpleNamespace(get_model_def=self.models.get, get_default_settings=lambda _: {},
                               list_queue=lambda: {}, get_model_schema=lambda _: {"metadata": {"fps": 24, "media_inputs": {}}},
                               get_model_availability=lambda _: {"status": "installed", "available": True},
                               _ensure_runtime=lambda: SimpleNamespace(module=self.module))

    def check(self, settings, model_def=None):
        return check_video_timing(self.session(), model_def or self.models[settings["model_type"]], settings, lambda value, _: value)

    def test_rejects_incident_before_submission_in_declared_validation(self):
        inputs = self.settings(video_length="10s", video_source="visual:source", video_guide="visual:source")
        with self.assertRaisesRegex(ValueError, r"control video.*continuation begins at frame 605"):
            validate_declared_settings(self.session(), inputs, lambda value, key: self.clip(604))
        self.assertEqual(inputs["video_guide"], "visual:source")
        self.assertEqual(inputs["video_length"], "10s")
        self.assertIsNone(self.check(self.settings(video_guide=None, video_prompt_type="")))
        result = preflight(self.session(), lambda settings: settings, None, settings=self.settings())
        self.assertFalse(result["valid"])
        self.assertFalse(result["submitted"])
        self.assertIn("continuation begins at frame 605", result["diagnostics"][0]["message"])

    def test_validated_control_matches_decoded_window_and_keeps_continuation_overlap(self):
        inputs = self.settings(video_guide=self.clip(846))
        report = self.check(inputs)
        window, = report["control_windows"]
        self.assertEqual(window, {"overlap_frames": 18, "guide_frames": {"video_guide": 260}, "output_frames": 242})
        result = preflight(self.session(), lambda settings: settings, None, settings=inputs)
        self.assertTrue(result["valid"], result["diagnostics"])
        self.assertEqual(result["tasks"][0]["video_timing"], report)
        definition = self.models[self.control_model]
        start, end = video_temporal.guide_read_range(definition, False, report["fps"], 604, 604 - 18, 846)
        control = decode_video_frames_ffmpeg(inputs["video_guide"], start, end - start, target_fps=report["fps"]).permute(3, 0, 1, 2)
        actual, _ = prepare_video_guide_and_mask([control], [None], None, (32, 32), 260, 17, frame_offset=5, guide_role="Control video")
        self.assertEqual(actual[0].shape[1], window["guide_frames"]["video_guide"])
        self.assertTrue(torch.equal(actual[0], control))

    def test_off_grid_partial_control_rejected_and_short_compatible_control_keeps_duration(self):
        with self.assertRaisesRegex(ValueError, r"21 frames.*5 or 22"):
            self.check(self.settings(video_guide=self.clip(607)))
        short_window, = self.check(self.settings(video_guide=self.clip(608)))["control_windows"]
        self.assertEqual(short_window, {"overlap_frames": 18, "guide_frames": {"video_guide": 22}, "output_frames": 242})
        with self.assertRaisesRegex(ValueError, r"window 2.*20 frames"):
            self.check(self.settings(video_length=532, video_guide=self.clip(950)))
        first, second = self.check(self.settings(video_length=532, video_guide=self.clip(952)))["control_windows"]
        self.assertEqual([first["guide_frames"]["video_guide"], second["guide_frames"]["video_guide"]], [362, 22])

    def test_control_future_alignment_and_mask_length(self):
        window, = self.check(self.settings(video_prompt_type="PVT"))["control_windows"]
        self.assertEqual(window["guide_frames"]["video_guide"], 260)
        with self.assertRaisesRegex(ValueError, r"video_mask ends before"):
            self.check(self.settings(video_guide=self.clip(846), video_mask=self.clip(845), video_prompt_type="PVA"))

    def test_reference_grid_and_budget_are_independent_of_the_continuation(self):
        inputs = self.settings(model_type=self.reference_model, video_prompt_type="V-U", video_guide=self.clip(56))
        self.assertEqual(self.check(inputs)["reference_frames"], {"video_guide": 56})
        with self.assertRaisesRegex(ValueError, r"reference video.*55 frames.*56"):
            self.check({**inputs, "video_guide": self.clip(55)})
        with self.assertRaisesRegex(ValueError, r"across all clips"):
            self.check({**inputs, "video_prompt_type": "V+-U", "video_guide": self.clip(192), "video_guide2": self.clip(192)})
        with self.assertRaisesRegex(ValueError, r"does not support this reference-video mode"):
            self.check({**inputs, "model_type": self.control_model})

    def test_native_excerpts_use_the_same_compatible_count_as_the_decoder(self):
        inputs = self.settings(model_type=self.reference_model, video_prompt_type="V1-U", custom_settings={"h3_video_excerpt_positions": "3s/2.5s"})
        result = self.check(inputs)
        self.assertEqual(result["reference_excerpt_frames"], [56])
        with self.assertRaisesRegex(ValueError, r"beyond the end"):
            self.check({**inputs, "custom_settings": {"h3_video_excerpt_positions": "30s/2.5s"}})
        from models.minimax_h3.excerpts import video_excerpt_ranges

        (start, count), = video_excerpt_ranges(inputs["video_guide"], "end", 24)
        self.assertEqual((start, count), (531, 73))
        self.assertEqual(self.check({**inputs, "custom_settings": {"h3_video_excerpt_positions": "end"}})["reference_excerpt_frames"], [73])

    def test_padding_policy_and_resampling_use_native_counts(self):
        definition = {**self.models[self.control_model], "pad_guide_video": True}
        inputs = self.settings(video_guide=self.clip(304, fps=12))
        window, = self.check(inputs, definition)["control_windows"]
        count = read_frame_count(inputs["video_guide"], 24, start_frame=586, max_frames=260)
        video = decode_video_frames_ffmpeg(inputs["video_guide"], 586, 260, target_fps=24).permute(3, 0, 1, 2)
        self.assertEqual(count, video.shape[1])
        actual, _ = prepare_video_guide_and_mask([video], [None], None, (32, 32), 260, 17,
                                                  frame_offset=5, any_guide_padding=True, guide_inpaint_color=127, guide_role="Control video")
        self.assertEqual(actual[0].shape[1], window["guide_frames"]["video_guide"])
        self.assertTrue(torch.equal(actual[0][:, :count].to(torch.uint8), video))

    def test_other_model_grid_and_modes_that_trim_output(self):
        definition = {"fps": 24, "frames_steps": 4, "frames_offset": 1, "control_video_trim": True}
        windows = [{"frame_num": 33, "output_frames": 33, "overlap_frames": 0}]
        arguments = (definition, {"video_guide": self.clip(21)}, None, windows, 24)
        with self.assertRaisesRegex(ValueError, r"would shorten.*window 1"):
            video_temporal.validate_guide_windows(*arguments, source_frames=0, has_start_image=False, flags="V")
        explicit_trim = video_temporal.validate_guide_windows(*arguments, source_frames=0, has_start_image=False, flags="V|")
        self.assertEqual(explicit_trim["control_windows"][0]["guide_frames"]["video_guide"], 21)
        self.assertEqual(explicit_trim["control_windows"][0]["output_frames"], 21)

    def test_preprocessing_refuses_unexpected_frame_loss_but_preserves_plain_continuation(self):
        frames = torch.zeros(3, 18, 1, 1)
        with self.assertRaisesRegex(ValueError, r"18 frames.*5 or 22"):
            prepare_video_guide_and_mask([frames], [frames[:1]], None, (1, 1), 260, 17, frame_offset=5, guide_role="Control video")
        source, _ = prepare_video_guide_and_mask([None], [None], frames, (1, 1), 260, 17, frame_offset=5)
        self.assertEqual(source[0].shape[1], 18)
