"""Training loop shared by the camera, LiDAR and fusion models (identical protocol => fair comparison)."""
from __future__ import annotations
import copy, csv, json, time
from pathlib import Path
import numpy as np
import yaml
import torch

from ..data.build import build_dataset, build_loader
from ..data.collate import move_to_device
from ..losses.detection_loss import DetectionLoss
from ..models.build import build_model
from ..evaluation.evaluate import count_parameters
from ..utils.logging import get_logger
from ..utils.reproducibility import hardware_info, set_seed


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for o in overrides or []:           # e.g. train.epochs=3  data.subset=64
        k, v = o.split("=", 1)
        node = cfg
        *parents, leaf = k.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(v)
    return cfg


def _plot_history(hist: list[dict], path: Path, title: str):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train"); ax[0].plot(ep, [h["val_loss"] for h in hist], label="validation")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("total loss"); ax[0].set_title(f"{title}: loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, [h["lr"] for h in hist]); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("learning rate"); ax[1].set_title("learning rate"); ax[1].grid(alpha=.3)
    path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None, scaler=None, use_amp=False, clip=None,
              max_steps=None, log=None, log_every=50):
    train = optimizer is not None
    model.train(train)
    sums, n = {}, 0
    lrs = []
    for step, batch in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        batch = move_to_device(batch, device)
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(batch)
            losses = loss_fn(out, batch["targets"])
            if not torch.isfinite(losses["total"]):
                raise FloatingPointError(f"non-finite loss at step {step}: { {k: float(v) for k, v in losses.items()} }. "
                                         "Try a lower learning rate, check the data, or disable AMP.")
        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(losses["total"]).backward()
                if clip: scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(optimizer); scaler.update()
            else:
                losses["total"].backward()
                if clip: torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            if scheduler is not None: scheduler.step()
            lrs.append(optimizer.param_groups[0]["lr"])
        bs = batch["image"].shape[0]
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + float(v) * bs
        n += bs
        if train and log and step % log_every == 0:
            log.info(f"  step {step}/{len(loader)}  loss {float(losses['total']):.4f}")
    return {k: v / max(n, 1) for k, v in sums.items()}, (lrs[-1] if lrs else None)


def run_training(cfg: dict, out_name: str | None = None, resume: str | None = None) -> dict:
    name = out_name or cfg.get("experiment", cfg["model"]["type"])
    ckpt_dir, log_dir = Path(cfg.get("paths", {}).get("checkpoints", "checkpoints")) / name, Path("results/logs") / name
    ckpt_dir.mkdir(parents=True, exist_ok=True); log_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(name, log_dir / "train.log")
    set_seed(cfg.get("seed", 42), cfg["train"].get("deterministic", False))
    dev_req = cfg["train"].get("device", "auto")
    device = torch.device("cuda" if (dev_req == "auto" and torch.cuda.is_available()) else ("cpu" if dev_req == "auto" else dev_req))
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    (log_dir / "config.yaml").write_text(yaml.safe_dump(cfg)); (log_dir / "hardware.json").write_text(json.dumps(hardware_info(), indent=2))
    log.info(f"device={device} amp={use_amp} model={cfg['model']['type']} hw={hardware_info()}")

    train_ds, val_ds = build_dataset(cfg, "train", training=True), build_dataset(cfg, "val", training=False)
    assert not (set(train_ds.ids) & set(val_ds.ids)), "train/val overlap!"
    log.info(f"train frames={len(train_ds)} val frames={len(val_ds)}")
    train_loader, val_loader = build_loader(train_ds, cfg, True), build_loader(val_ds, cfg, False)
    model = build_model(cfg).to(device)
    log.info(f"parameters: {count_parameters(model)}")
    tc = cfg["train"]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc.get("weight_decay", 1e-2))
    steps_per_epoch = min(len(train_loader), tc.get("max_steps_per_epoch") or len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=tc["lr"], total_steps=max(1, tc["epochs"] * steps_per_epoch), pct_start=tc.get("warmup_frac", 0.1))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    loss_fn = DetectionLoss(cfg.get("loss", {}))
    start_epoch, best, bad, hist = 0, float("inf"), 0, []
    if resume:
        ck = torch.load(resume, map_location=device)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
        start_epoch, best, hist = ck["epoch"] + 1, ck["best_val"], ck.get("history", [])
        log.info(f"resumed from {resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, tc["epochs"]):
        t0 = time.time()
        tr, lr = run_epoch(model, train_loader, loss_fn, device, optimizer, scheduler, scaler, use_amp, tc.get("grad_clip", 10.0),
                           tc.get("max_steps_per_epoch"), log)
        va, _ = run_epoch(model, val_loader, loss_fn, device, use_amp=use_amp, max_steps=tc.get("max_val_steps"))
        rec = dict(epoch=epoch, train_loss=tr["total"], val_loss=va["total"], lr=lr, seconds=round(time.time() - t0, 1),
                   **{f"train_{k}": v for k, v in tr.items() if k != "total"}, **{f"val_{k}": v for k, v in va.items() if k != "total"})
        hist.append(rec)
        log.info(f"epoch {epoch + 1}/{tc['epochs']}  train {tr['total']:.4f}  val {va['total']:.4f}  lr {lr:.2e}  ({rec['seconds']}s)")
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), epoch=epoch,
                     best_val=min(best, va["total"]), history=hist, config=cfg)
        torch.save(state, ckpt_dir / "last.pt")
        if va["total"] < best:
            best, bad = va["total"], 0
            torch.save(state, ckpt_dir / "best.pt"); log.info("  new best validation loss -> best.pt")
        else:
            bad += 1
            if tc.get("early_stop_patience") and bad >= tc["early_stop_patience"]:
                log.info(f"early stopping after {bad} epochs without improvement"); break
        (log_dir / "history.json").write_text(json.dumps(hist, indent=2))
        with open(log_dir / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
        _plot_history(hist, Path("results/figures") / f"{name}_training_curves.png", name)
    return dict(best_val_loss=best, epochs_run=len(hist), checkpoint=str(ckpt_dir / "best.pt"))
