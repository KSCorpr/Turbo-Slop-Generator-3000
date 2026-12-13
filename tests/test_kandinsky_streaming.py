"""Kandinsky batch memory decisions and optional CPU PyTorch transfer checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from scripts.tools import run_kandinsky_sr as runner

try:
    import torch
except ImportError:
    torch = None


class BatchTests(unittest.TestCase):
    def test_auto_uses_free_vram_and_preserves_manual_choice(self):
        backend = Mock()
        backend.cuda.get_device_properties.return_value.total_memory = 24 * 1024**3
        backend.cuda.mem_get_info.return_value = (10 * 1024**3, 24 * 1024**3)
        self.assertEqual(runner._resolve_memory_mode(backend, "auto"), "sequential")
        pipe = Mock()
        with patch.object(runner, "_try_attach_strata_ring") as attach:
            runner._configure_memory(pipe, backend, "sequential", "cuda", None)
            attach.assert_not_called()
            runner._configure_memory(pipe, backend, "sequential", "cuda", None, automatic=True)
            attach.assert_called_once()

    def test_batch_headroom_tracks_largest_padded_canvas(self):
        with TemporaryDirectory() as root:
            jobs = []
            for n in (256, 1024):
                path = Path(root) / f"{n}.png"
                Image.new("L", (n, n)).save(path)
                jobs.append({"input": path})
            self.assertEqual(runner._batch_plan(jobs, 4, 1024, 8), (3.25, 1))
            self.assertEqual(runner._batch_plan(jobs, 4, 1024, 10), (4, 2))
            self.assertEqual(runner._batch_plan(jobs[:1], 2, 1024, 10), (3 + 1/64, 1))

    def test_retry_only_current_image_once_with_no_resident_cache(self):
        backend = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=MemoryError))
        ring = Mock(num_resident_blocks=7)
        job = Mock(side_effect=[MemoryError(), None])
        self.assertEqual(runner._run_job(backend, ring, job, 2), 1)
        self.assertEqual([call.args for call in job.call_args_list], [(2,), (1,)])
        ring.release_gpu.assert_called_once()
        ring.ensure_gpu_ready.assert_called_once_with(cache_vram_gb=0)
        ring.num_resident_blocks = 0
        job = Mock(side_effect=MemoryError())
        with self.assertRaises(MemoryError):
            runner._run_job(backend, ring, job)
        job.assert_called_once()


@unittest.skipUnless(torch, "Optional PyTorch environment")
class TransferTests(unittest.TestCase):
    def test_resident_budget(self):
        from scripts.tools._strata_ring import _resident_count
        self.assertEqual(_resident_count(50, 2, 104, 4), 50)
        self.assertEqual(_resident_count(50, 2, 102, 4), 47)
        self.assertEqual(_resident_count(50, 2, 100, 4, 20), 10)
        self.assertEqual(_resident_count(50, 2, 1, 4), 0)

    def test_stream_and_release_match_original_with_parameters_and_buffers(self):
        from scripts.tools._strata_ring import StrataRingModuleList
        with torch.no_grad():
            for n in (2, 3, 6):
                blocks = torch.nn.ModuleList(torch.nn.Sequential(
                    torch.nn.Linear(8, 8), torch.nn.BatchNorm1d(8)) for _ in range(n)).eval()
                x = torch.randn(4, 8)
                expected = [block(x) for block in blocks]
                ring = StrataRingModuleList(blocks, device="cpu", enable_timing=False)
                ring.ensure_gpu_ready()
                with torch.inference_mode():
                    for _ in range(3):
                        self.assertTrue(all(torch.equal(block(x), y)
                                            for block, y in zip(ring, expected, strict=True)))
                    ring.release_gpu()
                    ring.ensure_gpu_ready(cache_vram_gb=0)
                    self.assertTrue(torch.equal(ring[0](x), expected[0]))
                ring.release_gpu()
                self.assertEqual(ring.active_vram_bytes, 0)
                self.assertTrue(all(torch.equal(block(x), y)
                                    for block, y in zip(blocks, expected, strict=True)))

    def test_failed_setup_restores_original_blocks(self):
        model = torch.nn.Module()
        blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(3))
        model.visual_transformer_blocks = blocks
        pipe = SimpleNamespace(transformer=model)
        x = torch.randn(3, 4)
        expected = [block(x) for block in blocks]
        with patch.object(model, "to", side_effect=[RuntimeError("allocation"), model]):
            with self.assertRaisesRegex(RuntimeError, "allocation"):
                runner._try_attach_strata_ring(pipe, torch, torch.device("cpu"))
        self.assertIs(model.visual_transformer_blocks, blocks)
        self.assertTrue(all(torch.equal(block(x), y)
                            for block, y in zip(blocks, expected, strict=True)))
