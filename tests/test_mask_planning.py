import unittest

from src.mask_planning import build_region_plan, point_to_box_distance, select_held_objects


class MaskPlanningTests(unittest.TestCase):
    def test_point_to_box_distance_is_zero_inside(self):
        self.assertEqual(point_to_box_distance((5, 5), (0, 0, 10, 10)), 0)

    def test_selects_object_nearest_to_wrist_not_background_object(self):
        detections = [
            {"id": 1, "label": "person", "box_xyxy": [100, 100, 300, 600]},
            {"id": 2, "label": "guitar", "box_xyxy": [280, 350, 430, 520]},
            {"id": 3, "label": "chair", "box_xyxy": [500, 100, 650, 600]},
        ]
        selected = select_held_objects(detections, [(290, 380)], (720, 1280))
        self.assertEqual([item["id"] for item in selected], [2])

    def test_ambiguous_multiple_people_fail_closed(self):
        detections = [
            {"id": 1, "label": "person", "box_xyxy": [0, 0, 50, 100]},
            {"id": 2, "label": "person", "box_xyxy": [60, 0, 110, 100]},
        ]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            build_region_plan(detections, detections, [(20, 50)], (120, 120))

    def test_no_held_object_near_wrist_fails_closed(self):
        detections = [
            {"id": 1, "label": "person", "box_xyxy": [100, 100, 300, 600]},
            {"id": 2, "label": "chair", "box_xyxy": [500, 100, 650, 600]},
        ]
        with self.assertRaisesRegex(ValueError, "No detected object"):
            select_held_objects(detections, [(300, 400)], (720, 1280))

    def test_plan_separates_source_object_and_generated_person_regions(self):
        source = [
            {"id": 1, "label": "person", "box_xyxy": [100, 100, 300, 600]},
            {"id": 2, "label": "book", "box_xyxy": [280, 350, 360, 450]},
        ]
        generated = [
            {"id": 1, "label": "person", "box_xyxy": [90, 80, 310, 610]},
        ]
        plan = build_region_plan(source, generated, [(290, 380)], (720, 1280))
        self.assertEqual(plan["source_regions"][0]["name"], "source_person")
        self.assertEqual(plan["source_regions"][1]["name"], "held_object_1")
        self.assertEqual(plan["generated_regions"][0]["name"], "generated_person")


if __name__ == "__main__":
    unittest.main()
