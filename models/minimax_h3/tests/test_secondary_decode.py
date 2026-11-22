# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from contextlib import nullcontext
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from models.minimax_h3.interrupt import GenerationInterrupted
from models.minimax_h3.minimax_h3_main import _load_video_vae
from models.minimax_h3.pipeline import MiniMaxH3Pipeline
from shared.default_device import set_default_cuda_device_from_arg


class SecondaryDecodeTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
        self.pipeline.vae = SimpleNamespace(decode_vram=None, weights_bytes=2800 << 20,
                                            TOKEN_ROW_BYTES=28 << 10, MIN_CALL_ROWS=14336, FIXED_BYTES=56 << 20)
        self.pipeline._active_secondary_video_vae = None
        self.pipeline._check_abort = Mock()
        self.decoder = Mock()
        self.load_decoder = Mock(return_value=self.decoder)
        self.pipeline.secondary_video_decoder = (1, self.load_decoder)
        self.video = Mock(is_cuda=True, device=torch.device("cuda:0"))
        self.progress = Mock()
        self.enterContext(patch("torch.cuda.device_count", return_value=2))
        self.enterContext(patch("torch.cuda.device", return_value=nullcontext()))
        self.enterContext(patch("torch.cuda.get_device_name", return_value="Secondary GPU"))
        self.free_vram = self.enterContext(patch("torch.cuda.mem_get_info", return_value=(7 << 30, 8 << 30)))
        self.ram = self.enterContext(patch("psutil.virtual_memory", return_value=SimpleNamespace(available=5 << 30)))

    def test_batch_decoder_keeps_frame_order_and_crops_each_clip(self):
        first = torch.arange(6).view(1, 1, 6, 1, 1)
        second = first + 10
        self.decoder.decode.side_effect = [first, second]
        decoded = self.pipeline._decode_video_batch(self.decoder, torch.cat((first, second)), 4, "truncate")
        self.assertEqual(decoded.flatten().tolist(), [0, 1, 2, 3, 10, 11, 12, 13])
        self.assertEqual([call.args[1] for call in self.decoder.decode.call_args_list], ["truncate", "truncate"])

    def test_secondary_uses_its_own_budget_and_returns_native_decoder_output(self):
        with patch.object(self.pipeline, "_decode_video_batch", return_value="decoded") as decode:
            self.assertEqual(self.pipeline._decode_video_on_secondary(self.video, 120, "truncate", self.progress), "decoded")
        device = torch.device("cuda:1")
        self.free_vram.assert_called_once_with(device)
        self.decoder.to.assert_called_once_with(device)
        self.video.cpu.return_value.to.assert_called_once_with(device)
        self.decoder.enable_tiling.assert_called_once_with(tile_sample_min_height=256, tile_sample_min_width=256)
        decode.assert_called_once_with(self.decoder, self.video.cpu.return_value.to.return_value, 120, "truncate")
        self.assertIn("Secondary GPU", self.progress.call_args.args[0])
        self.assertIsNone(self.pipeline._active_secondary_video_vae)

    def test_wrong_device_or_low_memory_skips_loading(self):
        for index, vram, ram in ((0, 7, 5), (2, 7, 5), (1, 1, 5), (1, 7, 1)):
            with self.subTest(index=index, vram=vram, ram=ram):
                self.pipeline.secondary_video_decoder = (index, self.load_decoder)
                self.free_vram.return_value = (vram << 30, 8 << 30)
                self.ram.return_value.available = ram << 30
                self.assertIsNone(self.pipeline._decode_video_on_secondary(self.video, 120, "truncate", self.progress))
        self.load_decoder.assert_not_called()

    def test_memory_error_falls_back_and_cancellation_propagates(self):
        with patch.object(self.pipeline, "_decode_video_batch", side_effect=torch.OutOfMemoryError):
            self.assertIsNone(self.pipeline._decode_video_on_secondary(self.video, 120, "truncate", self.progress))
        self.assertIn("VAE Decoding", self.progress.call_args.args[0])
        self.assertIsNone(self.pipeline._active_secondary_video_vae)
        self.pipeline._check_abort.side_effect = (None, None, GenerationInterrupted())
        with patch.object(self.pipeline, "_decode_video_batch", return_value="decoded"):
            with self.assertRaises(GenerationInterrupted):
                self.pipeline._decode_video_on_secondary(self.video, 120, "truncate", self.progress)
        self.assertIsNone(self.pipeline._active_secondary_video_vae)

    def test_secondary_loader_uses_only_native_decoder_weights(self):
        with patch("models.minimax_h3.minimax_h3_main.MiniMaxH3VideoVAE") as create, \
             patch("models.minimax_h3.minimax_h3_main.fl.locate_file", return_value="checkpoint"), \
             patch("models.minimax_h3.minimax_h3_main.os.path.getsize", return_value=1024), \
             patch("models.minimax_h3.minimax_h3_main.quant_router.load_metadata_state_dict",
                   return_value=({"encoder.conv_in.weight": SimpleNamespace(dtype=torch.float16)},)), \
             patch("models.minimax_h3.minimax_h3_main.offload.load_model_data") as load:
            vae = _load_video_vae("checkpoint", qkv_splitting=False, decoder_only=True)
        checkpoint = {"decoder.block.weight": 1, "decoder.block.weight_scale": 2,
                      "post_quant_conv.weight": 3, "encoder.conv_in.weight": 4, "quant_conv.weight": 5}
        self.assertEqual(load.call_args.kwargs["preprocess_sd"](checkpoint), dict(list(checkpoint.items())[:3]))
        self.assertIs(vae, create.return_value)
        self.assertFalse(hasattr(vae, "encoder"))
        self.assertEqual(vae._model_dtype, torch.float16)


class DecodeDeviceArgumentTests(unittest.TestCase):
    def test_dual_gpu_keeps_primary_first_and_maps_decoder(self):
        argv = ["wgp.py", "--gpu=cuda:2", "--h3-video-decode-gpu", "0"]
        with patch.object(sys, "argv", argv), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2"}):
            self.assertTrue(set_default_cuda_device_from_arg("gpu", secondary_arg="h3-video-decode-gpu"))
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2,0")
            self.assertEqual(argv, ["wgp.py", "--gpu=cuda:0", "--h3-video-decode-gpu", "1"])

    def test_standard_launch_keeps_single_gpu_mask(self):
        with patch.object(sys, "argv", ["wgp.py", "--gpu", "cuda:2"]), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2"}):
            self.assertTrue(set_default_cuda_device_from_arg("gpu", secondary_arg="h3-video-decode-gpu"))
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")
