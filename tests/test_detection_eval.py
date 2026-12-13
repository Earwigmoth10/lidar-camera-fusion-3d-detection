import unittest, numpy as np
from src.preprocessing.point_cloud_utils import BEVGrid
from src.detection.target_assignment import build_targets, dense_reg_from_targets, gaussian_radius
from src.detection.postprocessing import decode_detections
from src.detection.box_utils import normalize_angle, iou3d_matrix
from src.evaluation.metrics import evaluate_class, evaluate_all, _ap_r40, precision_recall_at_score
from src.evaluation.evaluate import evaluate_predictions


class TestTargets(unittest.TestCase):
    def test_encode_decode_roundtrip(self):
        g = BEVGrid()
        boxes = np.array([[20.3, 5.1, -0.9, 3.9, 1.6, 1.5, 0.4], [35.7, -10.2, -1.0, 0.8, 0.6, 1.8, -2.0], [50.0, 0.0, -1.0, 1.8, 0.6, 1.7, 3.0]])
        labels = np.array([0, 1, 2])
        t = build_targets(boxes, labels, g, 3)
        self.assertEqual(int(t["mask"].sum()), 3)
        for k, lab in enumerate(labels):
            self.assertEqual(t["heatmap"][lab].max(), 1.0)
        dec = decode_detections(t["heatmap"], dense_reg_from_targets(t, g), g, score_thr=0.5)
        self.assertEqual(len(dec["boxes"]), 3)
        order = np.argsort(dec["boxes"][:, 0])
        np.testing.assert_allclose(dec["boxes"][order][:, :6], boxes[:, :6], atol=1e-5)
        np.testing.assert_allclose(normalize_angle(dec["boxes"][order][:, 6] - boxes[:, 6]), 0, atol=1e-5)
        self.assertEqual(dec["labels"][order].tolist(), [0, 1, 2])
        self.assertTrue(np.allclose(np.diag(iou3d_matrix(dec["boxes"][order], boxes)), 1.0, atol=1e-5))

    def test_empty_frame_and_out_of_range(self):
        g = BEVGrid()
        t = build_targets(np.zeros((0, 7)), np.zeros(0, int), g, 3)
        self.assertEqual(t["mask"].sum(), 0); self.assertEqual(t["heatmap"].max(), 0)
        far = build_targets(np.array([[200, 0, 0, 4, 2, 1.5, 0.0]]), np.array([0]), g, 3)
        self.assertEqual(far["mask"].sum(), 0)
        dec = decode_detections(t["heatmap"], np.zeros((8, *g.bev_shape), np.float32), g)
        self.assertEqual(len(dec["boxes"]), 0)

    def test_ignored_labels_skipped_and_max_objs(self):
        g = BEVGrid()
        boxes = np.array([[10 + 2 * i, 0, -1, 4, 2, 1.5, 0] for i in range(10)])
        t = build_targets(boxes, np.array([-1] * 5 + [0] * 5), g, 3, max_objs=3)
        self.assertEqual(int(t["mask"].sum()), 3)

    def test_gaussian_radius_monotonic(self):
        self.assertGreater(gaussian_radius(10, 10), gaussian_radius(3, 3))


def _gt(boxes, names, diff):
    return dict(gt_boxes=np.array(boxes, float).reshape(-1, 7), gt_names=np.array(names, dtype=object), gt_difficulty=np.array(diff))


def _pred(boxes, scores, labels):
    return dict(boxes=np.array(boxes, float).reshape(-1, 7), scores=np.array(scores, float), labels=np.array(labels, int))


class TestMetrics(unittest.TestCase):
    car = [10, 0, -1, 4, 1.8, 1.5, 0.0]

    def test_perfect_and_empty(self):
        gts = [_gt([self.car], ["Car"], [0])]
        self.assertAlmostEqual(evaluate_class([_pred([self.car], [0.9], [0])], gts, "Car", 0)["ap"], 100.0)
        self.assertEqual(evaluate_class([_pred([], [], [])], gts, "Car", 0)["ap"], 0.0)

    def test_no_gt_gives_nan(self):
        self.assertTrue(np.isnan(evaluate_class([_pred([], [], [])], [_gt([], [], [])], "Car", 0)["ap"]))

    def test_iou_threshold_and_localisation_error(self):
        gts = [_gt([self.car], ["Car"], [0])]
        shifted = list(self.car); shifted[0] += 1.2     # IoU ~0.5: fails Car@0.7, passes @0.3
        p = [_pred([shifted], [0.9], [0])]
        self.assertEqual(evaluate_class(p, gts, "Car", 0)["ap"], 0.0)
        self.assertAlmostEqual(evaluate_class(p, gts, "Car", 0, iou_thr=0.3)["ap"], 100.0)

    def test_false_positive_lowers_precision_not_recall(self):
        gts = [_gt([self.car], ["Car"], [0])]
        fp = [50, 20, -1, 4, 1.8, 1.5, 0]
        p = [_pred([fp, self.car], [0.9, 0.5], [0, 0])]     # FP ranked above TP -> precision 0.5 at full recall
        self.assertAlmostEqual(evaluate_class(p, gts, "Car", 0)["ap"], 50.0)

    def test_duplicate_detection_counts_as_fp(self):
        gts = [_gt([self.car], ["Car"], [0])]
        p = [_pred([self.car, self.car], [0.9, 0.8], [0, 0])]
        r = evaluate_class(p, gts, "Car", 0)
        self.assertEqual(r["n_det"], 2); self.assertAlmostEqual(r["ap"], 100.0)   # TP first; FP after full recall doesn't hurt R40 AP

    def test_difficulty_and_ignored_neighbours(self):
        gts = [_gt([self.car, [30, 5, -1, 4, 1.8, 1.5, 0]], ["Car", "Car"], [0, 2])]     # easy + hard
        p = [_pred([self.car], [0.9], [0])]
        self.assertEqual(evaluate_class(p, gts, "Car", 0, difficulty=0)["n_gt"], 1)
        self.assertAlmostEqual(evaluate_class(p, gts, "Car", 0, difficulty=0)["ap"], 100.0)
        self.assertEqual(evaluate_class(p, gts, "Car", 0, difficulty=2)["n_gt"], 2)
        self.assertLess(evaluate_class(p, gts, "Car", 0, difficulty=2)["ap"], 100.0)
        # detection on a Van is ignored (neither TP nor FP) for Car
        van = [_gt([self.car], ["Van"], [0])]
        r = evaluate_class(p, van, "Car", 0)
        self.assertEqual(r["n_det"], 0); self.assertTrue(np.isnan(r["ap"]))

    def test_distance_range(self):
        gts = [_gt([self.car, [50, 0, -1, 4, 1.8, 1.5, 0]], ["Car", "Car"], [0, 0])]
        p = [_pred([self.car], [0.9], [0])]
        near = evaluate_class(p, gts, "Car", 0, distance_range=(0, 20)); far = evaluate_class(p, gts, "Car", 0, distance_range=(40, 70))
        self.assertAlmostEqual(near["ap"], 100.0); self.assertEqual(far["ap"], 0.0); self.assertEqual(far["n_gt"], 1)

    def test_ap_r40_manual(self):
        # 2 GT; detections TP, FP, TP  -> recall .5,.5,1 ; precision 1,.5,.667
        ap, _, _ = _ap_r40([(0.9, 1), (0.8, 0), (0.7, 1)], 2)
        expected = (20 * 1.0 + 20 * (2 / 3)) / 40
        self.assertAlmostEqual(ap, 100 * expected, places=6)

    def test_evaluate_all_structure_and_pr(self):
        gts = [_gt([self.car], ["Car"], [0])]; p = [_pred([self.car], [0.9], [0])]
        res = evaluate_predictions(p, gts, ("Car", "Pedestrian", "Cyclist"), distance_ranges=[(0, 20)])
        self.assertEqual(res["overall"]["3d"]["Car"]["Easy"], 100.0)
        self.assertIsNone(res["overall"]["3d"]["Pedestrian"]["Easy"])    # no GT -> undefined, not 0
        pr = precision_recall_at_score(p, gts, "Car", 0, 0.5)
        self.assertEqual((pr["precision"], pr["recall"]), (1.0, 1.0))
        self.assertIn("0-20m", res["by_distance"])


if __name__ == "__main__":
    unittest.main()
