"""Aggregate results/metrics/*_{split}.json (REAL evaluation outputs only) into tables and comparison figures."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); a = ap.parse_args()
    files = sorted(Path("results/metrics").glob(f"*_{a.split}.json"))
    files = [f for f in files if not f.name.startswith(("robustness", "dataset_check"))]
    if not files:
        sys.exit(f"No results/metrics/*_{a.split}.json found. Train and evaluate models first - nothing is fabricated here.")
    res = {f.name.replace(f"_{a.split}.json", ""): json.loads(f.read_text()) for f in files}
    names = list(res); diffs = ["Easy", "Moderate", "Hard"]
    lines = [f"| model | " + " | ".join(f"3D mAP {d}" for d in diffs) + " | " + " | ".join(f"BEV mAP {d}" for d in diffs) + " | ms/frame | params (M) |",
             "|" + "---|" * 9]
    for n, r in res.items():
        o, e = r["overall"], r["efficiency"]
        lines.append(f"| {n} | " + " | ".join(str(o["3d"]["mAP"][d]) for d in diffs) + " | " + " | ".join(str(o["bev"]["mAP"][d]) for d in diffs)
                     + f" | {e['model_ms_per_frame']:.1f} | {e['total'] / 1e6:.2f} |")
    Path("results/metrics").mkdir(exist_ok=True, parents=True); Path(f"results/metrics/summary_{a.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4)); w = 0.8 / len(names)
    for k, mode in enumerate(("3d", "bev")):
        for i, n in enumerate(names):
            ax[k].bar(np.arange(3) + i * w, [res[n]["overall"][mode]["mAP"][d] or 0 for d in diffs], w, label=n)
        ax[k].set_xticks(np.arange(3) + w * (len(names) - 1) / 2); ax[k].set_xticklabels(diffs); ax[k].set_ylabel(f"{mode.upper()} mAP (%)"); ax[k].set_title(f"{mode.upper()} mAP ({a.split})"); ax[k].grid(axis="y", alpha=.3)
    ax[0].legend(); fig.tight_layout(); fig.savefig(f"results/figures/metric_comparison_{a.split}.png", dpi=150)
    fig, ax = plt.subplots(figsize=(5, 3.6)); ax.bar(names, [res[n]["efficiency"]["model_ms_per_frame"] for n in names]); ax.set_ylabel("ms / frame (model forward)")
    ax.set_title("Runtime (this hardware)"); fig.tight_layout(); fig.savefig(f"results/figures/runtime_comparison_{a.split}.png", dpi=150)
    print("figures saved in results/figures/")


if __name__ == "__main__":
    main()
