import json
import unittest
from pathlib import Path

from src.model_preflight import evaluate_preflight, read_model_config


class ModelPipelinePlanTests(unittest.TestCase):
    def test_pipeline_is_sequential_and_gpu_models_are_unloaded(self):
        data = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertEqual([s["order"] for s in data["stages"]], list(range(1, len(data["stages"]) + 1)))
        self.assertTrue(all(s["unload_after"] for s in data["stages"] if s["gpu_load"]))
        self.assertEqual(data["gpu_memory_policy"]["max_concurrent_gpu_models"], 1)

    def test_gpu_launch_is_disabled_until_quality_gates_pass(self):
        data = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertFalse(data["target_runtime"]["launch_enabled"])
        self.assertGreaterEqual(len(data["selection_policy"]["do_not_launch_until"]), 6)

    def test_mimicmotion_is_selected_and_wan_is_not_in_default_path(self):
        data = json.loads(Path("config/model_pipeline.json").read_text())
        self.assertIn("Tencent MimicMotion", data["selection_policy"]["default_full_body_candidate"])
        generation = next(s for s in data["stages"] if s["name"] == "full_body_motion_generation")
        self.assertEqual(generation["base_model_repository"],
                         "stabilityai/stable-video-diffusion-img2vid-xt-1-1")
        serialized = json.dumps(data).lower()
        self.assertNotIn("wan2.1", serialized)
        self.assertNotIn("wan2.2", serialized)

    def test_mimicmotion_preflight_fails_closed(self):
        config = read_model_config()
        self.assertEqual(config["model_family"], "Tencent MimicMotion")
        self.assertFalse(config["allow_gpu_launch"])
        runtime = {
            "cuda_available": True,
            "gpu_count": 1,
            "gpus": [{"index": 0, "name": "Tesla T4", "total_memory_bytes": 16 * 1024**3,
                      "compute_capability": [7, 5]}],
            "free_disk_bytes": 100 * 1024**3,
        }
        report = evaluate_preflight(config, runtime)
        self.assertFalse(report["ok"])
        self.assertTrue(any("not production-ready" in reason for reason in report["reasons"]))
        self.assertTrue(any("adapter" in reason for reason in report["reasons"]))
        self.assertTrue(any("8-frame/2-overlap" in reason for reason in report["reasons"]))


if __name__ == "__main__":
    unittest.main()
