"""Experiments D/E: controlled offline degradations (simulations, NOT real adverse-weather data).

Usage: python scripts/run_robustness.py --split val --models camera=checkpoints/camera/best.pt lidar=... fusion=...
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCENARIOS = {
    "clean": {},
    "lidar_drop_50": dict(lidar_drop_ratio=0.5), "lidar_drop_80": dict(lidar_drop_ratio=0.8),
    "lidar_range_30m": dict(lidar_max_range=30.0), "lidar_noise_5cm": dict(lidar_noise_std=0.05),
    "image_dark_30pct": dict(image_brightness=0.3), "image_noise_30": dict(image_noise_std=30.0),
    "camera_unavailable": dict(image_blackout=True), "lidar_unavailable": dict(lidar_blackout=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint ...")
    ap.add_argument("--split", default="val", choices=["val", "test"]); ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4); ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if a.split == "test" and not a.final_test: sys.exit("use --final-test to evaluate on the test split")
    import torch
    from src.data.build import build_dataset
    from src.data.transforms import Degradation
    from src.evaluation.evaluate import evaluate_model
    from src.models.build import build_grid, build_model
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else "cpu" if a.device == "auto" else a.device)
    results = {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location="cpu"); cfg = ck["config"]
        model = build_model(cfg); model.load_state_dict(ck["model"]); model.to(device)
        results[name] = {}
        for sc, kw in SCENARIOS.items():
            ds = build_dataset(cfg, a.split, False, Degradation(**kw))
            r = evaluate_model(model, ds, build_grid(cfg), device, None, batch_size=a.batch_size, distance_ranges=None)
            results[name][sc] = {m: r["overall"][m]["mAP"] for m in ("bev", "3d")}
            print(name, sc, results[name][sc])
    out = Path("results/metrics") / f"robustness_{a.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(dict(scenarios=SCENARIOS, results=results), indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
