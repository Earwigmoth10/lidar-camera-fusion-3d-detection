"""Dataset-agnostic utilities: integrity reports and leakage-aware splitting."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np


@dataclass
class IntegrityReport:
    n_frames: int = 0
    missing: dict = field(default_factory=dict)       # modality -> [ids]
    corrupted: dict = field(default_factory=dict)     # modality -> [(id, reason)]
    inconsistent: list = field(default_factory=list)  # [(id, reason)]
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not (any(self.missing.values()) or any(self.corrupted.values()) or self.inconsistent)

    def to_dict(self) -> dict:
        return dict(n_frames=self.n_frames, ok=self.ok, missing=self.missing, corrupted=self.corrupted,
                    inconsistent=self.inconsistent, stats=self.stats)

    def summary(self) -> str:
        lines = [f"frames checked : {self.n_frames}", f"overall status : {'OK' if self.ok else 'PROBLEMS FOUND'}"]
        for k, v in self.missing.items():
            if v: lines.append(f"missing {k:<8}: {len(v)} (e.g. {v[:3]})")
        for k, v in self.corrupted.items():
            if v: lines.append(f"corrupted {k:<6}: {len(v)} (e.g. {v[:2]})")
        if self.inconsistent:
            lines.append(f"inconsistent   : {len(self.inconsistent)} (e.g. {self.inconsistent[:2]})")
        for k, v in self.stats.items():
            lines.append(f"{k:<15}: {v}")
        return "\n".join(lines)


def make_block_splits(ids: list[str], ratios=(0.7, 0.15, 0.15), block_size: int = 50, seed: int = 42) -> dict:
    """Split frame ids into train/val/test using *contiguous blocks* of ids.

    KITTI frames come from continuous driving sequences, so neighbouring frames are almost duplicates.
    A random per-frame split would leak. Assigning whole blocks reduces (but, without the sequence
    mapping, cannot fully eliminate) leakage at block borders. If you have the sequence/drive ids or the
    standard ImageSets/{train,val}.txt, prefer those -- see ``read_split_file``.
    """
    ids = sorted(ids, key=lambda s: int(s) if s.isdigit() else s)
    blocks = [ids[i:i + block_size] for i in range(0, len(ids), block_size)]
    nb = len(blocks)
    if nb < 3:
        raise ValueError(f"need at least 3 blocks for train/val/test, got {nb}; reduce block_size")
    order = np.random.default_rng(seed).permutation(nb)
    n_train = min(max(1, round(ratios[0] * nb)), nb - 2)
    n_val = min(max(1, round(ratios[1] * nb)), nb - n_train - 1)   # remaining blocks (>=1) form the test split
    names = ["train"] * n_train + ["val"] * n_val + ["test"] * (nb - n_train - n_val)
    out = {"train": [], "val": [], "test": []}
    for b_idx, name in zip(order, names):
        out[name].extend(blocks[b_idx])
    return {k: sorted(v, key=lambda s: int(s) if s.isdigit() else s) for k, v in out.items()}


def read_split_file(path: str | Path) -> list[str]:
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


def write_splits(splits: dict, out_dir: str | Path) -> None:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in splits.items():
        (out_dir / f"{k}.txt").write_text("\n".join(v) + "\n")
    (out_dir / "split_summary.json").write_text(json.dumps({k: len(v) for k, v in splits.items()}, indent=2))


def assert_disjoint(splits: dict) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(splits[a]) & set(splits[b])
            if inter:
                raise ValueError(f"splits '{a}' and '{b}' overlap on {len(inter)} frames, e.g. {sorted(inter)[:3]}")
