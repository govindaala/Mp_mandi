import tempfile
import unittest
from pathlib import Path

from kaggle.mimicmotion_adapter import (
    UPSTREAM_COMMIT, patch_cpu_vae_decode, force_dwpose_cpu, write_inference_config
)


class MimicMotionAdapterTests(unittest.TestCase):
    def test_upstream_revision_is_pinned(self):
        self.assertEqual(len(UPSTREAM_COMMIT), 40)

    def test_gpu_vae_patch_is_applied_once_and_is_idempotent(self):
        original = (
            "            self.vae.decoder.to(device)\n"
            "            frames = self.decode_latents(latents, num_frames, decode_chunk_size)\n"
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pipeline.py"
            path.write_text(original)
            patch_cpu_vae_decode(path)
            patched = path.read_text()
            self.assertIn("self.vae.decoder.to(device)", patched)
            self.assertIn("_decode_chunk = min(int(decode_chunk_size or 2), 2)", patched)
            self.assertIn("MIMIC_TIMING_VAE_DECODE_GPU_SECONDS=", patched)
            self.assertIn("VAE_GPU_OOM_FALLBACK=CPU_FP32", patched)
            self.assertIn('self.vae.decoder.to("cpu", dtype=torch.float32)', patched)
            patch_cpu_vae_decode(path)
            self.assertEqual(path.read_text(), patched)

    def test_cpu_vae_patch_fails_closed_on_upstream_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pipeline.py"
            path.write_text("changed upstream code")
            with self.assertRaises(RuntimeError):
                patch_cpu_vae_decode(path)

    def test_dwpose_is_forced_to_cpu(self):
        original = 'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dwpose_detector.py"
            path.write_text(original)
            force_dwpose_cpu(path)
            self.assertIn("device = torch.device(\"cpu\")", path.read_text())

    def test_config_uses_official_16_6_tiling_and_source_fps(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.yaml"
            write_inference_config(path, Path("/source.mp4"), Path("/real_ref.png"), 29.97)
            data = path.read_text()
            self.assertIn("num_frames: 16", data)
            self.assertIn("frames_overlap: 6", data)
            self.assertIn("sample_stride: 1", data)
            self.assertIn("fps: 29.97", data)
            with self.assertRaises(ValueError):
                write_inference_config(path, Path("/source.mp4"), Path("/real_ref.png"),
                                       30, tile_frames=8, tile_overlap=2)


if __name__ == "__main__":
    unittest.main()
