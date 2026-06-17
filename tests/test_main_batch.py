import unittest
from pathlib import Path

import numpy as np

from main import (
    build_output_path,
    collect_split_images,
    normalize_depth,
    plan_two_stage_resize,
    restore_depth_to_original_size,
)


class MainBatchTests(unittest.TestCase):
    def test_plan_two_stage_resize(self):
        plan = plan_two_stage_resize(orig_h=1080, orig_w=1920, process_res=504, patch_size=14)
        self.assertEqual(plan.scaled_hw, (284, 504))
        self.assertEqual(plan.model_hw, (280, 504))

    def test_restore_depth_to_original_size(self):
        depth_model = np.random.rand(280, 504).astype(np.float32)
        depth_restored = restore_depth_to_original_size(
            depth_model=depth_model,
            scaled_hw=(284, 504),
            orig_hw=(1080, 1920),
        )
        self.assertEqual(depth_restored.shape, (1080, 1920))
        self.assertEqual(depth_restored.dtype, np.float32)

    def test_build_output_path_preserves_split_subdirs(self):
        input_root = Path("/tmp/in")
        image_path = input_root / "train" / "scene1" / "cam0" / "frame_001.jpg"
        output_root = Path("/tmp/out")

        npz_path = build_output_path(image_path, input_root, output_root)

        self.assertEqual(npz_path, Path("/tmp/out/train/scene1/cam0/frame_001.npz"))

    def test_collect_split_images_limits_to_requested_splits(self):
        input_root = Path(self.create_temp_dir())
        (input_root / "train").mkdir()
        (input_root / "val").mkdir()
        (input_root / "other").mkdir()
        train_image = input_root / "train" / "a.jpg"
        val_image = input_root / "val" / "b.png"
        other_image = input_root / "other" / "c.jpg"
        train_image.touch()
        val_image.touch()
        other_image.touch()

        image_paths, missing_splits = collect_split_images(input_root, ["train", "val", "test"])

        self.assertEqual(image_paths, [train_image, val_image])
        self.assertEqual(missing_splits, ["test"])

    def test_normalize_depth_outputs_float32_unit_range(self):
        depth = np.array([[2.0, 4.0], [6.0, 8.0]], dtype=np.float32)
        norm = normalize_depth(depth)

        self.assertEqual(norm.dtype, np.float32)
        self.assertAlmostEqual(float(norm.min()), 0.0)
        self.assertAlmostEqual(float(norm.max()), 1.0)

    def test_normalize_depth_constant_input_returns_zero_map(self):
        depth = np.ones((3, 3), dtype=np.float32) * 5.0
        norm = normalize_depth(depth)
        self.assertTrue(np.all(norm == 0.0))

    def create_temp_dir(self) -> str:
        self.addCleanup(self._cleanup_temp_dirs)
        if not hasattr(self, "_temp_dirs"):
            self._temp_dirs = []
        import tempfile

        temp_dir = tempfile.mkdtemp()
        self._temp_dirs.append(temp_dir)
        return temp_dir

    def _cleanup_temp_dirs(self) -> None:
        import shutil

        for temp_dir in getattr(self, "_temp_dirs", []):
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
