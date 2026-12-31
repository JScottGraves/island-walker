"""Checks for spark_gen's bookkeeping: python3 tools/test_spark_gen.py (no Spark needed)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spark_gen import latest_mesh, parse_jobs, picture_names  # noqa: E402


class SparkGenTests(unittest.TestCase):
    def test_parses_name_equals_prompt_and_name_equals_picture(self):
        self.assertEqual(parse_jobs(["slab=a cracked concrete slab, studio photo", "step=ref/step.png"]),
                         [("slab", "a cracked concrete slab, studio photo"), ("step", "ref/step.png")])

    def test_rejects_a_job_without_a_name(self):
        with self.assertRaises(SystemExit):
            parse_jobs(["just a prompt"])
        with self.assertRaises(SystemExit):
            parse_jobs(["bad name=prompt"])

    def test_picks_the_newest_mesh_of_each_name(self):
        listing = ["20261231-050930-ridge2-s0.glb", "20261231-050450-ridge-s0.glb", "20261230-120000-ridge-s0.glb",
                   "20261231-050348-step-s0.glb", "notes.txt"]
        self.assertEqual(latest_mesh(listing, "ridge"), "20261231-050450-ridge-s0.glb")
        self.assertEqual(latest_mesh(listing, "ridge2"), "20261231-050930-ridge2-s0.glb")
        self.assertIsNone(latest_mesh(listing, "slab"))

    def test_names_each_picture_by_part_and_take(self):
        # ComfyUI writes PREFIX_00001_.png, PREFIX_00002_.png ...: the newest `batch` of them.
        listing = ["kit_slab_00003_.png", "kit_slab_00004_.png", "kit_slab_00001_.png", "kit_step_00001_.png"]
        self.assertEqual(picture_names(listing, "kit_slab", 2), ["kit_slab_00003_.png", "kit_slab_00004_.png"])


if __name__ == "__main__":
    unittest.main()
