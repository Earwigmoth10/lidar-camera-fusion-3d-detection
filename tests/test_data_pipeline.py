import tempfile, unittest, pathlib
import numpy as np
from tests.helpers import make_calibration, make_scene, write_fake_kitti
from src.preprocessing.camera_preprocessing import CameraPreprocessor, adapt_projection_matrix, load_image_rgb, denormalize
from src.preprocessing.lidar_preprocessing import LidarPreprocessor, load_velodyne_bin, validate_point_cloud, CorruptedFileError
from src.preprocessing.point_cloud_utils import BEVGrid, points_to_pillars, filter_range, points_in_boxes
from src.calibration.projection import project_points
from src.data.transforms import global_augmentation, Degradation, degrade_points, degrade_image
from src.data.kitti_dataset import KittiDetectionDataset, check_kitti_integrity, parse_label_file, kitti_difficulty
from src.data.dataset import make_block_splits, assert_disjoint
from src.detection.box_utils import iou3d_matrix


class TestCameraPreprocessing(unittest.TestCase):
    def test_shape_normalisation_and_transform(self):
        img = np.random.default_rng(0).integers(0, 255, (375, 1242, 3), dtype=np.uint8)
        out = CameraPreprocessor((192, 640))(img)
        self.assertEqual(out["image"].shape, (3, 192, 640)); self.assertEqual(out["image"].dtype, np.float32)
        nh, nw = out["valid_hw"]
        self.assertLessEqual(nh, 192); self.assertLessEqual(nw, 640)
        T = out["transform"]; self.assertAlmostEqual(T[0, 0], nw / 1242); self.assertAlmostEqual(T[1, 1], nh / 375)
        self.assertTrue((out["image"][:, nh:, :] == 0).all())  # padding neutral
        self.assertEqual(denormalize(out["image"]).shape, (192, 640, 3))

    def test_projection_after_resize_stays_on_same_scene_point(self):
        calib = make_calibration(); rng = np.random.default_rng(1)
        _, pts = make_scene(rng)
        img = np.zeros((375, 1242, 3), np.uint8)
        pre = CameraPreprocessor((192, 640))(img)
        r0 = project_points(pts[:, :3], calib.lidar2img, (375, 1242))
        r1 = project_points(pts[:, :3], adapt_projection_matrix(calib.lidar2img, pre["transform"]), pre["valid_hw"])
        both = r0.mask & r1.mask
        self.assertGreater(both.sum(), 100)
        np.testing.assert_allclose(r1.uv[both], (r0.uv[both] * np.diag(pre["transform"])[:2]), atol=1e-6)

    def test_missing_and_corrupt_image(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError): load_image_rgb(pathlib.Path(d) / "x.png")
            bad = pathlib.Path(d) / "bad.png"; bad.write_bytes(b"not a png")
            with self.assertRaises(IOError): load_image_rgb(bad)


class TestLidarPreprocessing(unittest.TestCase):
    def test_pillars(self):
        grid = BEVGrid(); _, pts = make_scene(np.random.default_rng(0))
        p = filter_range(pts, grid.point_cloud_range)
        pillars, coords, n = points_to_pillars(p, grid, 32, 12000)
        self.assertEqual(pillars.shape[1:], (32, 4)); self.assertEqual(len(coords), len(n))
        self.assertTrue((n >= 1).all() and (n <= 32).all())
        nx, ny = grid.grid_size
        self.assertTrue((coords[:, 0] < nx).all() and (coords[:, 1] < ny).all() and (coords >= 0).all())
        self.assertLessEqual(n.sum(), len(p))
        # every stored point lies inside its pillar
        i = len(coords) // 2; k = n[i]
        px = pillars[i, :k, 0]; self.assertTrue(((px - grid.point_cloud_range[0]) // grid.voxel_size == coords[i, 0]).all())
        # padded entries are zero
        self.assertTrue((pillars[i, k:] == 0).all())

    def test_max_pillars_respected(self):
        grid = BEVGrid(); _, pts = make_scene(np.random.default_rng(0))
        out = LidarPreprocessor(grid, 32, 50)(pts)
        self.assertEqual(len(out["pillar_coords"]), 50)

    def test_empty_cloud(self):
        out = LidarPreprocessor(BEVGrid())(np.zeros((0, 4), np.float32))
        self.assertEqual(out["pillars"].shape[0], 0)

    def test_validation_and_corruption(self):
        pts = np.zeros((200, 4), np.float32); self.assertEqual(validate_point_cloud(pts), [])
        pts[0, 0] = np.nan; self.assertTrue(validate_point_cloud(pts))
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "a.bin"; f.write_bytes(b"123")
            with self.assertRaises(CorruptedFileError): load_velodyne_bin(f)
            with self.assertRaises(FileNotFoundError): load_velodyne_bin(pathlib.Path(d) / "none.bin")

    def test_bev_grid_geometry(self):
        g = BEVGrid((0, -40, -3, 70.4, 40, 1), 0.32, 2)
        self.assertEqual(g.grid_size, (220, 250)); self.assertEqual(g.bev_shape, (110, 125))
        c = g.cell_centers(); self.assertEqual(c.shape, (110, 125, 2))
        np.testing.assert_allclose(g.xy_to_cell_float(c[3, 7]), [3.5, 7.5], atol=1e-5)


class TestAugmentation(unittest.TestCase):
    def test_global_aug_keeps_projection_exact(self):
        calib = make_calibration(); rng = np.random.default_rng(0)
        boxes, pts = make_scene(rng)
        M = calib.lidar2img
        p2, b2, M2 = global_augmentation(pts, boxes, M, rng, rot_range=(-0.4, 0.4), scale_range=(0.9, 1.1))
        uv_a = project_points(pts[:, :3], M, (375, 1242)); uv_b = project_points(p2[:, :3], M2, (375, 1242))
        np.testing.assert_allclose(uv_a.uv[uv_a.mask], uv_b.uv[uv_a.mask], atol=1e-3)  # float32 points -> sub-milli-pixel error
        # points stay inside their (transformed) boxes
        before = points_in_boxes(pts[:, :3], boxes); after = points_in_boxes(p2[:, :3], b2)
        np.testing.assert_array_equal(before, after)

    def test_degradation(self):
        rng = np.random.default_rng(0); pts = np.random.default_rng(1).uniform(-50, 50, (10000, 4)).astype(np.float32)
        self.assertLess(len(degrade_points(pts, Degradation(lidar_drop_ratio=0.5), rng)), 6000)
        self.assertTrue((np.hypot(*degrade_points(pts, Degradation(lidar_max_range=20), rng)[:, :2].T) <= 20).all())
        self.assertEqual(len(degrade_points(pts, Degradation(lidar_blackout=True), rng)), 0)
        img = np.full((10, 10, 3), 200, np.uint8)
        self.assertEqual(degrade_image(img, Degradation(image_brightness=0.5), rng).max(), 100)
        self.assertEqual(degrade_image(img, Degradation(image_blackout=True), rng).max(), 0)


class TestKittiDataset(unittest.TestCase):
    """Integration test on SYNTHETIC KITTI-format files (not real data)."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = pathlib.Path(cls.tmp.name)
        cls.gt = write_fake_kitti(cls.root, n_frames=4)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_sample_contents_and_label_conversion(self):
        ds = KittiDetectionDataset(self.root, "training", camera_pre=CameraPreprocessor((192, 640)),
                                   lidar_pre=LidarPreprocessor(BEVGrid()))
        self.assertEqual(len(ds), 4)
        s = ds[0]
        self.assertEqual(s["image"].shape, (3, 192, 640)); self.assertEqual(s["lidar2img"].shape, (3, 4))
        self.assertEqual(s["targets"]["heatmap"].shape, (3, 110, 125))
        # labels round-trip through KITTI camera-frame text format back to the original lidar boxes
        np.testing.assert_allclose(s["gt_boxes"][:, :6], self.gt["000000"][:, :6], atol=2e-2)
        self.assertEqual(s["gt_names"].tolist(), ["Car"] * 3)   # DontCare dropped
        self.assertGreater(s["targets"]["mask"].sum(), 0)

    def test_integrity_clean(self):
        rep = check_kitti_integrity(self.root, "training")
        self.assertTrue(rep.ok, rep.summary())
        self.assertEqual(rep.n_frames, 4)
        self.assertIn("label-vs-P2 2D IoU", rep.stats); self.assertIn("GT boxes with LiDAR pts", rep.stats)

    def test_integrity_detects_problems(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); write_fake_kitti(root, n_frames=3)
            (root / "training" / "velodyne" / "000001.bin").unlink()
            (root / "training" / "image_2" / "000002.png").write_bytes(b"junk")
            rep = check_kitti_integrity(root, "training")
            self.assertFalse(rep.ok)
            self.assertIn("000001", rep.missing["lidar"]); self.assertEqual(rep.corrupted["image"][0][0], "000002")

    def test_mismatched_calibration_is_flagged(self):
        """Break Tr_velo_to_cam (5 m lateral error). Boxes then miss the real LiDAR points -> must be flagged."""
        from src.calibration.calibration import KittiCalibration
        from tests.helpers import make_calibration
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); write_fake_kitti(root, n_frames=3)
            cal = make_calibration(); tr = cal.Tr_velo_to_cam[:3].copy(); tr[0, 3] += 5.0
            bad = KittiCalibration(cal.P2, cal.R0_rect, tr)
            for f in (root / "training" / "calib").glob("*.txt"): f.write_text(bad.to_text())
            rep = check_kitti_integrity(root, "training")
            self.assertFalse(rep.ok)
            self.assertTrue(any("LiDAR points" in str(x) for x in rep.inconsistent), rep.summary())

    def test_difficulty_thresholds(self):
        self.assertEqual(kitti_difficulty(50, 0, 0.0), 0); self.assertEqual(kitti_difficulty(30, 1, 0.2), 1)
        self.assertEqual(kitti_difficulty(30, 2, 0.4), 2); self.assertEqual(kitti_difficulty(20, 0, 0.0), -1)

    def test_splits_disjoint_and_complete(self):
        ids = [f"{i:06d}" for i in range(1000)]
        s = make_block_splits(ids, block_size=50, seed=1)
        assert_disjoint(s); self.assertEqual(sum(len(v) for v in s.values()), 1000)
        self.assertEqual(s, make_block_splits(ids, block_size=50, seed=1))    # deterministic
        # whole blocks stay together
        self.assertTrue(all(len({int(i) // 50 for i in v}) * 50 == len(v) for v in s.values()))
        tiny = make_block_splits([f"{i:06d}" for i in range(12)], block_size=2)
        self.assertTrue(all(len(v) > 0 for v in tiny.values()), tiny)   # regression: test split was empty
        with self.assertRaises(ValueError): make_block_splits(["1", "2"], block_size=1)
        with self.assertRaises(ValueError): assert_disjoint({"a": ["1"], "b": ["1"]})


if __name__ == "__main__":
    unittest.main()
