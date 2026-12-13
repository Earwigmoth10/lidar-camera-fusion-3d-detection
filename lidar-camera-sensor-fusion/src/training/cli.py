import argparse, sys
from pathlib import Path


def train_main(default_config: str, expected_type: str):
    ap = argparse.ArgumentParser(description=f"Train the {expected_type} model")
    ap.add_argument("--config", default=default_config)
    ap.add_argument("--override", nargs="*", default=[], help="dotted overrides, e.g. train.epochs=2 data.subset=64")
    ap.add_argument("--name", default=None, help="experiment name (default: config 'experiment')")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()
    try:
        import torch  # noqa: F401
    except ImportError:
        sys.exit("PyTorch is not installed. Run: pip install -r requirements.txt  (see README for CUDA builds)")
    from .trainer import load_config, run_training
    cfg = load_config(a.config, a.override)
    if cfg["model"]["type"] != expected_type:
        sys.exit(f"{a.config} has model.type={cfg['model']['type']} but this script trains '{expected_type}'")
    print(run_training(cfg, a.name, a.resume))
