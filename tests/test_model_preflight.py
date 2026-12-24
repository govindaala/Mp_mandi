import unittest

from src.model_preflight import evaluate_preflight


class ModelPreflightTests(unittest.TestCase):
    def setUp(self):
        self.runtime = {
            "cuda_available": True,
            "gpu_count": 1,
            "gpus": [{"index": 0, "name": "Tesla T4", "total_memory_bytes": 16 * 1024**3,
                      "compute_capability": [7, 5]}],
            "free_disk_bytes": 100 * 1024**3,
        }
        self.config = {
            "status": "candidate_not_production",
            "model_family": "Tencent MimicMotion",
            "variant": "MimicMotion_1-1 with 16-frame inference tiles",
            "allow_gpu_launch": False,
            "production_adapter_status": "not_implemented",
            "precision": "float16",
            "upstream_tile_frames": 16,
            "vae_decode_device": "cpu_candidate",
            "multi_view_reference_fusion": "not_supported_by_official_inference_entrypoint",
            "project_batching_compatible": "not_yet_verified",
        }

    def test_candidate_model_is_blocked(self):
        result = evaluate_preflight(self.config, self.runtime)
        self.assertFalse(result["ok"])
        self.assertTrue(any("not production-ready" in reason for reason in result["reasons"]))

    def test_low_disk_is_blocked(self):
        runtime = dict(self.runtime, free_disk_bytes=2 * 1024**3)
        result = evaluate_preflight(self.config, runtime)
        self.assertFalse(result["ok"])
        self.assertTrue(any("disk" in reason.lower() for reason in result["reasons"]))

    def test_unverified_adapter_and_batching_are_blocked(self):
        config = dict(self.config, status="production_ready", allow_gpu_launch=True)
        result = evaluate_preflight(config, self.runtime)
        self.assertFalse(result["ok"])
        self.assertTrue(any("adapter" in reason.lower() for reason in result["reasons"]))
        self.assertTrue(any("8-frame/2-overlap" in reason for reason in result["reasons"]))

    def test_missing_masks_composite_and_hf_access_block_launch(self):
        config = dict(self.config, status="production_ready", allow_gpu_launch=True,
                       production_adapter_status="verified", project_batching_compatible="verified",
                       person_object_mask_status="not_implemented",
                       compositing_status="not_implemented",
                       hf_access_status="public_model_repo_access_not_runtime_verified",\n                       license_review_status="not_reviewed")
        result = evaluate_preflight(config, self.runtime)
        self.assertFalse(result["ok"])
        self.assertTrue(any("held-object masks" in reason for reason in result["reasons"]))
        self.assertTrue(any("compositing" in reason for reason in result["reasons"]))
        self.assertTrue(any("license" in reason.lower() for reason in result["reasons"]))


if __name__ == "__main__":
    unittest.main()
