"""PyTorch tests. They are SKIPPED automatically when torch is missing (as in the original development sandbox);
run them on a machine with PyTorch:  python -m unittest tests.test_torch_models -v"""
import copy, tempfile, unittest, pathlib
import numpy as np
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from tests.helpers import write_fake_kitti


def small_cfg(model_type="fusion", fusion="cross_attention", root="x", split_dir="y"):
    return {
        "seed": 0, "experiment": f"unit_{model_type}",
        "data": dict(root=root, split_dir=split_dir, classes=["Car", "Pedestrian", "Cyclist"], image_size=[96, 320],
                     point_cloud_range=[0.0, -40.0, -3.0, 70.4, 40.0, 1.0], voxel_size=0.64, max_points_per_pillar=16,
                     max_pillars=3000, max_objs=16, num_workers=0, photometric_aug=False, global_aug=False, subset=None),
        "model": dict(type=model_type, out_stride=2, bev_channels=16,
                      camera=dict(backbone="tiny_resnet", out_channels=16), lidar=dict(pillar_channels=16, backbone_channels=[16, 16, 16], out_channels=16),
                      lift=dict(z_samples=[-1.4, -0.6]), head=dict(channels=16),
                      fusion=dict(type=fusion, heads=2, modality_dropout=dict(camera=0.5, lidar=0.0))),
        "loss": {}, "train": dict(epochs=1, batch_size=2, lr=1e-3, amp=False, device="cpu", max_steps_per_epoch=2, max_val_steps=1,
                                  early_stop_patience=None),
        "paths": dict(checkpoints="__ckpt_test__"),
    }


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestTorchModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = pathlib.Path(cls.tmp.name)
        write_fake_kitti(cls.root, n_frames=4)
        (cls.root / "splits").mkdir()
        (cls.root / "splits" / "train.txt").write_text("000000\n000001\n"); (cls.root / "splits" / "val.txt").write_text("000002\n000003\n")

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def cfg(self, t="fusion", f="cross_attention"):
        return small_cfg(t, f, str(self.root), str(self.root / "splits"))

    def batch(self, cfg, n=2):
        from src.data.build import build_dataset
        from src.data.collate import kitti_collate
        ds = build_dataset(cfg, "train", training=False)
        return kitti_collate([ds[i % len(ds)] for i in range(n)]), ds

    def test_camera_encoder_shapes(self):
        from src.models.camera_encoder import CameraEncoder
        e = CameraEncoder("tiny_resnet", 16); out = e(torch.randn(2, 3, 96, 320))
        self.assertEqual(out["features"].shape, (2, 16, 12, 40))

    def test_lidar_encoder_shape_and_empty_input(self):
        from src.models.build import build_grid
        from src.models.lidar_encoder import LidarEncoder
        cfg = self.cfg(); b, _ = self.batch(cfg); grid = build_grid(cfg)
        enc = LidarEncoder(grid, 16, (16, 16, 16), 16)
        self.assertEqual(tuple(enc(b).shape), (2, 16, *grid.bev_shape))
        b["pillars"] = b["pillars"][:0]; b["pillar_coords"] = b["pillar_coords"][:0]; b["pillar_num_points"] = b["pillar_num_points"][:0]
        self.assertEqual(tuple(enc(b).shape), (2, 16, *grid.bev_shape))

    def test_projection_lift_hits_expected_pixel(self):
        """A feature map whose value encodes pixel column must be sampled at the projected column."""
        from src.models.build import build_grid
        from src.models.fusion_modules import CameraToBEV
        cfg = self.cfg(); b, _ = self.batch(cfg); grid = build_grid(cfg)
        lift = CameraToBEV(grid, [-1.0], (96, 320))
        feat = torch.linspace(0, 1, 40).view(1, 1, 1, 40).expand(2, 1, 12, 40).contiguous()   # value = x position in [0,1]
        cam, mask = lift(feat, b["lidar2img"])
        M = b["lidar2img"][0].double(); c = torch.from_numpy(grid.cell_centers()).double()
        i, j = 20, 60
        p = torch.tensor([c[i, j, 0], c[i, j, 1], -1.0, 1.0], dtype=torch.double)
        uvd = M @ p
        if mask[0, 0, i, j]:
            expected = (uvd[0] / uvd[2]) / 320
            self.assertAlmostEqual(float(cam[0, 0, 0, i, j]), float(expected), delta=0.03)

    def test_all_models_forward_and_loss(self):
        from src.losses.detection_loss import DetectionLoss
        from src.models.build import build_model, build_grid
        for t, f in (("camera", None), ("lidar", None), ("fusion", "concat"), ("fusion", "gated"), ("fusion", "cross_attention")):
            cfg = self.cfg(t, f or "concat"); b, _ = self.batch(cfg)
            m = build_model(cfg); m.train(); out = m(b)
            H, W = build_grid(cfg).bev_shape
            self.assertEqual(tuple(out["heatmap"].shape), (2, 3, H, W)); self.assertEqual(tuple(out["reg"].shape), (2, 8, H, W))
            loss = DetectionLoss()(out, b["targets"]); self.assertTrue(torch.isfinite(loss["total"]), (t, f))
            loss["total"].backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters()))

    def test_fusion_uses_both_modalities(self):
        """Zeroing either input branch must change the fused output (otherwise the fusion ignores that modality)."""
        from src.models.build import build_model
        cfg = self.cfg("fusion", "cross_attention"); cfg["model"]["fusion"]["modality_dropout"] = dict(camera=0.0, lidar=0.0)
        b, _ = self.batch(cfg); torch.manual_seed(0); m = build_model(cfg).eval()
        with torch.no_grad():
            full = m(b)["heatmap"]
            b2 = dict(b); b2["camera_available"] = torch.zeros(2, dtype=torch.bool); nocam = m(b2)["heatmap"]
            b3 = dict(b); b3["lidar_available"] = torch.zeros(2, dtype=torch.bool); nolid = m(b3)["heatmap"]
        self.assertGreater(float((full - nocam).abs().max()), 1e-6); self.assertGreater(float((full - nolid).abs().max()), 1e-6)

    def test_loss_empty_frame_and_perfect_prediction(self):
        from src.losses.detection_loss import DetectionLoss, heatmap_focal_loss
        t = dict(heatmap=torch.zeros(1, 3, 8, 8), ind=torch.zeros(1, 4, dtype=torch.long), mask=torch.zeros(1, 4), reg=torch.zeros(1, 4, 8))
        out = dict(heatmap=torch.randn(1, 3, 8, 8), reg=torch.randn(1, 8, 8, 8))
        self.assertTrue(torch.isfinite(DetectionLoss()(out, t)["total"]))
        hm = torch.zeros(1, 1, 8, 8); hm[0, 0, 3, 3] = 1
        good = torch.full((1, 1, 8, 8), -12.0); good[0, 0, 3, 3] = 12.0
        self.assertLess(float(heatmap_focal_loss(good, hm)), 1e-3)
        self.assertGreater(float(heatmap_focal_loss(-good, hm)), 1.0)

    def test_overfit_single_batch_and_train_smoke(self):
        """Loss must go down when overfitting one tiny batch -> gradients/targets/decoding are wired correctly."""
        from src.losses.detection_loss import DetectionLoss
        from src.models.build import build_model
        cfg = self.cfg("fusion", "gated"); b, _ = self.batch(cfg); torch.manual_seed(0)
        m = build_model(cfg); m.train(); opt = torch.optim.Adam(m.parameters(), 3e-3); lf = DetectionLoss(); losses = []
        for _ in range(25):
            opt.zero_grad(); l = lf(m(b), b["targets"])["total"]; l.backward(); opt.step(); losses.append(float(l))
        self.assertLess(min(losses[-5:]), 0.8 * losses[0])

    def test_end_to_end_training_checkpoint_and_inference(self):
        from src.training.trainer import run_training
        from src.inference.predict import Predictor
        cfg = self.cfg("fusion", "gated")
        res = run_training(cfg, "unit_fusion_smoke")
        ck = pathlib.Path(res["checkpoint"]); self.assertTrue(ck.is_file())
        r = self.root / "training"
        det = Predictor(ck, "cpu").predict(r / "image_2" / "000000.png", r / "velodyne" / "000000.bin", r / "calib" / "000000.txt", score_thr=0.0)
        self.assertEqual(det["boxes"].shape[1], 7); self.assertEqual(len(det["boxes"]), len(det["scores"]))


if __name__ == "__main__":
    unittest.main()
