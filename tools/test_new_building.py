"""Checks for new_building: python3 tools/test_new_building.py (no Blender needed)."""
import ast
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from new_building import add_to_registry, module_name, plan_lines, script  # noqa: E402

REGISTRY = '''public enum KitBuildings {
    public static let names = ["barracks", "pilot-shack"]
}
'''


class NewBuildingTests(unittest.TestCase):
    def test_module_name_from_model_name(self):
        self.assertEqual(module_name("mess-hall"), "mess_hall")
        with self.assertRaises(SystemExit):
            module_name("Mess Hall")

    def test_plan_has_a_front_door_and_windows(self):
        lines = plan_lines(3)
        self.assertEqual(lines["front"], ["wallwin", "walldoor", "wallwin"])
        self.assertEqual(lines["back"], ["wallwin"] * 3)
        self.assertEqual(lines["west"], ["wallwin", "wall"])
        self.assertEqual(lines["east"], ["wallwin", "wall"])
        self.assertEqual(plan_lines(1)["front"], ["walldoor"])

    def test_script_is_python_naming_its_model(self):
        src = script("mess-hall", bays=2, rooms=["hall"])
        ast.parse(src)
        self.assertIn('K.Kit("mess-hall")', src)
        self.assertIn('"mess-hall.glb"', src)
        self.assertIn("bays=2", src)
        self.assertIn('rooms=["hall"]', src)
        self.assertIn('("front", 0)', src)            # the door: the front's middle bay of two

    def test_adds_the_name_to_the_registry_once(self):
        once = add_to_registry(REGISTRY, "mess-hall")
        self.assertIn('["barracks", "pilot-shack", "mess-hall"]', once)
        self.assertEqual(add_to_registry(once, "mess-hall"), once)


if __name__ == "__main__":
    unittest.main()
