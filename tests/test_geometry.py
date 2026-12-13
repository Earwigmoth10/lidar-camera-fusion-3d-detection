import unittest, numpy as np
from src.calibration.calibration import KittiCalibration, CalibrationError
from src.calibration.projection import project_lidar_to_image, depth_consistency_error, project_points
from src.detection.box_utils import (boxes_to_corners, bev_iou_matrix, iou3d_matrix, nms_bev, kitti_cam_box_to_lidar,
                                     lidar_box_to_kitti_cam, normalize_angle, validate_boxes)
from tests.helpers import make_calibration


class TestCalibration(unittest.TestCase):
    def setUp(self): self.c = make_calibration()

    def test_roundtrip_lidar_rect(self):
        p = np.random.default_rng(0).uniform(-30, 30, (100, 3))
        np.testing.assert_allclose(self.c.rect_to_lidar(self.c.lidar_to_rect(p)), p, atol=1e-9)

    def test_known_point(self):
        # a point 10 m straight ahead of the LiDAR lies on the camera's optical axis offset by the extrinsic translation
        rect = self.c.lidar_to_rect(np.array([[10.0, 0, 0]]))
        np.testing.assert_allclose(rect[0], [-0.004, -0.07, 9.73], atol=1e-9)
        uv, d = self.c.rect_to_image(rect)
        x, z = rect[0, 0], rect[0, 2]
        P = self.c.P2
        # by hand: u = (fx*x + cx*z + tx) / (z + tz)
        expected_u = (P[0, 0] * x + P[0, 2] * z + P[0, 3]) / (z + P[2, 3])
        expected_v = (P[1, 1] * rect[0, 1] + P[1, 2] * z + P[1, 3]) / (z + P[2, 3])
        self.assertAlmostEqual(uv[0, 0], expected_u, places=9)
        self.assertAlmostEqual(uv[0, 1], expected_v, places=9)
        self.assertAlmostEqual(d[0], z + P[2, 3], places=12)

    def test_lidar2img_equals_chain(self):
        p = np.random.default_rng(1).uniform(1, 40, (50, 3))
        uv, d = self.c.lidar_to_image(p)
        h = np.c_[p, np.ones(50)] @ self.c.lidar2img.T
        np.testing.assert_allclose(h[:, :2] / h[:, 2:], uv, atol=1e-8)
        np.testing.assert_allclose(h[:, 2], d, atol=1e-9)

    def test_depth_consistency(self):
        self.assertLess(depth_consistency_error(np.random.default_rng(2).uniform(-20, 50, (200, 3)), self.c), 1e-9)

    def test_behind_camera_and_bounds_filtered(self):
        pts = np.array([[10, 0, 0], [-10, 0, 0], [10, 100, 0], [10, 0, 100.0]])
        r = project_lidar_to_image(pts, self.c, (375, 1242))
        self.assertEqual(r.mask.tolist(), [True, False, False, False])

    def test_rotation_validation(self):
        with self.assertRaises(CalibrationError):
            KittiCalibration(self.c.P2, np.eye(3) * 2, self.c.Tr_velo_to_cam[:3])
        with self.assertRaises(CalibrationError):
            KittiCalibration(np.full((3, 4), np.nan), np.eye(3), self.c.Tr_velo_to_cam[:3])

    def test_file_roundtrip(self):
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "c.txt"; p.write_text(self.c.to_text())
            c2 = KittiCalibration.from_file(p)
            np.testing.assert_allclose(c2.lidar2img, self.c.lidar2img, rtol=1e-10)
            with self.assertRaises(CalibrationError): KittiCalibration.from_file(pathlib.Path(d) / "nope.txt")

    def test_resize_adapts_projection(self):
        from src.preprocessing.camera_preprocessing import adapt_projection_matrix
        p = np.array([[15.0, 2.0, -0.5]])
        uv0 = project_points(p, self.c.lidar2img, (375, 1242)).uv
        T = np.diag([0.5, 0.5, 1.0])
        uv1 = project_points(p, adapt_projection_matrix(self.c.lidar2img, T), (188, 621)).uv
        np.testing.assert_allclose(uv1, uv0 * 0.5, atol=1e-9)


class TestBoxes(unittest.TestCase):
    def test_corners_volume_and_centre(self):
        b = np.array([[5, 2, -1, 4, 2, 1.5, 0.7]])
        c = boxes_to_corners(b)[0]
        np.testing.assert_allclose(c.mean(0), b[0, :3], atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(c[0] - c[3]), 4.0)   # length
        self.assertAlmostEqual(np.linalg.norm(c[0] - c[1]), 2.0)   # width
        self.assertAlmostEqual(np.linalg.norm(c[0] - c[4]), 1.5)   # height

    def test_iou_identity_and_disjoint(self):
        b = np.array([[10, 0, 0, 4, 2, 1.5, 0.3]])
        self.assertAlmostEqual(bev_iou_matrix(b, b)[0, 0], 1.0, places=6)
        self.assertAlmostEqual(iou3d_matrix(b, b)[0, 0], 1.0, places=6)
        far = b + np.array([[50, 0, 0, 0, 0, 0, 0]])
        self.assertEqual(bev_iou_matrix(b, far)[0, 0], 0.0)

    def test_iou_known_overlap(self):
        a = np.array([[0, 0, 0, 2, 2, 2, 0.0]]); b = np.array([[1, 0, 0, 2, 2, 2, 0.0]])
        self.assertAlmostEqual(bev_iou_matrix(a, b)[0, 0], 2 / 6, places=6)      # 2 overlap / (4+4-2)
        self.assertAlmostEqual(iou3d_matrix(a, b)[0, 0], 4 / 12, places=6)
        c = np.array([[0, 0, 1, 2, 2, 2, 0.0]])  # shifted up by half height
        self.assertAlmostEqual(iou3d_matrix(a, c)[0, 0], 4 / 12, places=6)

    def test_iou_rotated_square(self):
        a = np.array([[0, 0, 0, 2, 2, 1, 0.0]]); b = np.array([[0, 0, 0, 2, 2, 1, np.pi / 4]])
        # octagon overlap area = 8*(sqrt2-1)... = 2*sqrt(2)*... compute analytically: 8(√2−1) ≈ 3.3137
        inter = 8 * (np.sqrt(2) - 1)
        self.assertAlmostEqual(bev_iou_matrix(a, b)[0, 0], inter / (8 - inter), places=5)

    def test_nms(self):
        boxes = np.array([[10, 0, 0, 4, 2, 1.5, 0], [10.2, 0, 0, 4, 2, 1.5, 0], [30, 5, 0, 4, 2, 1.5, 0]])
        keep = nms_bev(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
        self.assertEqual(sorted(keep.tolist()), [0, 2])

    def test_kitti_cam_lidar_roundtrip(self):
        c = make_calibration(); rng = np.random.default_rng(3)
        for _ in range(20):
            box = np.array([rng.uniform(5, 50), rng.uniform(-10, 10), rng.uniform(-1.5, 0), 3.9, 1.6, 1.5, rng.uniform(-3.1, 3.1)])
            k = lidar_box_to_kitti_cam(box, c)
            back = kitti_cam_box_to_lidar(k["loc"], k["h"], k["w"], k["l"], k["ry"], c)
            np.testing.assert_allclose(back[:6], box[:6], atol=1e-9)
            self.assertAlmostEqual(float(normalize_angle(back[6] - box[6])), 0.0, places=9)

    def test_known_kitti_heading_convention(self):
        c = make_calibration()
        # rotation_y = 0 means the car's length axis points along camera +x (right) = LiDAR -y
        b = kitti_cam_box_to_lidar([0, 1.6, 20], 1.5, 1.6, 3.9, 0.0, c)
        self.assertAlmostEqual(abs(float(normalize_angle(b[6]))), np.pi / 2, places=6)
        self.assertAlmostEqual(float(np.sin(b[6])), -1.0, places=6)

    def test_validate_boxes(self):
        b = np.array([[0, 0, 0, 1, 1, 1, 0], [0, 0, 0, -1, 1, 1, 0], [np.nan, 0, 0, 1, 1, 1, 0]])
        self.assertEqual(validate_boxes(b).tolist(), [True, False, False])


if __name__ == "__main__":
    unittest.main()
