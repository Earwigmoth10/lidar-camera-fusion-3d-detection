"""Evaluate a trained checkpoint. The TEST split is only evaluated with --final-test (never use it for model selection)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final-test", action="store_true", help="required to touch the test split")
    ap.add_argument("--batch-size", type=int, default=4); ap.add_argument("--device", default="auto"); ap.add_argument("--tag", default=None)
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args()
    if a.split == "test" and not a.final_test:
        sys.exit("Refusing to evaluate on the test split without --final-test (test data must not guide model selection).")
    try:
        import torch
    except ImportError:
        sys.exit("PyTorch is not installed (pip install -r requirements.txt).")
    from src.data.build import build_dataset
    from src.evaluation.evaluate import evaluate_model
    from src.models.build import build_grid, build_model
    ck = torch.load(a.checkpoint, map_location="cpu"); cfg = ck["config"]
    if a.data_root: cfg["data"]["root"] = a.data_root
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device))
    model = build_model(cfg); model.load_state_dict(ck["model"]); model.to(device)
    ds = build_dataset(cfg, a.split, training=False)
    tag = a.tag or cfg.get("experiment", cfg["model"]["type"])
    out = Path("results/metrics") / f"{tag}_{a.split}.json"
    res = evaluate_model(model, ds, build_grid(cfg), device, out, batch_size=a.batch_size)
    print(f"saved {out}")
    for mode in ("bev", "3d"):
        print(mode.upper(), {c: res["overall"][mode][c] for c in list(cfg["data"]["classes"]) + ["mAP"]})


if __name__ == "__main__":
    main()
