import unittest

from src.model_preflight import evaluate_preflight


class ModelPreflightTests(unittest.TestCase):
    def test_candidate_model_is_blocked(self):
        config = {
            "status": "candidate_not_production",
            "model_family": "One-to-All Animation",
            "variant": "1.3B_2",
            "allow_gpu_launch": False,
        }
        runtime = {
            "cuda_available": True,
            "gpus": [{"index": 0, "name": "Tesla T4", "total_memory_bytes": 16 * 1024**3}],
            "free_disk_bytes": 100 * 1024**3,
        }
        result = evaluate_preflight(config, runtime)
        self.assertFalse(result["ok"])
        self.assertTrue(any("candidate" in reason for reason in result["reasons"]))

    def test_low_disk_is_blocked(self):
        config = {
            "status": "production_ready",
            "model_family": "One-to-All Animation",
            "variant": "1.3B_2",
            "allow_gpu_launch": True,
            "fp16_port_status": "verified",
            "target_runtime": "Kaggle T4 16GB",
        }
        runtime = {
            "cuda_available": True,
            "gpus": [{"index": 0, "name": "Tesla T4", "total_memory_bytes": 16 * 1024**3,
                      "compute_capability": [7, 5]}],
            "free_disk_bytes": 2 * 1024**3,
        }
        result = evaluate_preflight(config, runtime)
        self.assertFalse(result["ok"])
        self.assertTrue(any("disk" in reason.lower() for reason in result["reasons"]))

    def test_upstream_bfloat16_is_blocked_on_t4(self):
        config = {
            "status": "production_ready",
            "model_family": "One-to-All Animation",
            "variant": "1.3B_2",
            "allow_gpu_launch": True,
            "upstream_default_precision": "bfloat16",
            "fp16_port_status": "not_implemented_or_verified",
            "target_runtime": "Kaggle T4 16GB",
        }
        runtime = {
            "cuda_available": True,
            "gpus": [{"index": 0, "name": "Tesla T4", "total_memory_bytes": 16 * 1024**3,
                      "compute_capability": [7, 5]}],
            "free_disk_bytes": 100 * 1024**3,
        }
        result = evaluate_preflight(config, runtime)
        self.assertFalse(result["ok"])
        self.assertTrue(any("BF16" in reason for reason in result["reasons"]))
        self.assertTrue(any("FP16" in reason for reason in result["reasons"]))


if __name__ == "__main__":
    unittest.main()
