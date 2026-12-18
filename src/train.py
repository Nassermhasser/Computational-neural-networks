"""Train one spatial variant and save its test predictions.

Example (GPU, full run):
    python -m src.train --dataset metr-la --spatial fixed --seed 1 --epochs 60 --milestones 20 30 40
Quick smoke test (CPU):
    python -m src.train --spatial fixed --epochs 1 --max_batches 20 --hidden 16 --layers 1 --out /tmp/check

Resumable: every epoch writes <out>/last.pt (model, optimiser, scheduler, RNG states, history).
Re-running the same command continues from the last finished epoch. With --deadline (unix time) the
script stops cleanly before an epoch that would not finish in time and exits with code 75 (PAUSED),
so a Kaggle session can end and save its output before the 12-hour limit.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import DATASETS, WindowDataset, dataset_paths, prepare
from src.metrics import evaluate, masked_mae_loss
from src.models import SPATIAL_CHOICES, Seq2Seq, count_params

PAUSED = 75


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASETS), default="metr-la")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--spatial", choices=SPATIAL_CHOICES, required=True)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--K", type=int, default=2, help="diffusion / attention hops")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--milestones", type=int, nargs="*", default=[20, 30, 40, 50])
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--cl_decay", type=float, default=2000.0,
                   help="scheduled-sampling decay (DCRNN uses 2000); 0 disables teacher forcing")
    p.add_argument("--amp", action="store_true", help="mixed precision (fp16 autocast) on GPU")
    p.add_argument("--max_batches", type=int, default=0, help="limit batches/epoch (0 = all)")
    p.add_argument("--max_eval_batches", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--deadline", type=float, default=0, help="unix time to stop before (0 = none)")
    p.add_argument("--out", default=None, help="run folder (default runs/<dataset>/<spatial>_s<seed>)")
    return p.parse_args()


def log(msg):
    print(msg, flush=True)


def _autocast(device, enabled):
    return torch.autocast("cuda", dtype=torch.float16, enabled=enabled and device == "cuda")


def _grad_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict(model, loader, scaler, device, max_batches=0, amp=False):
    model.eval()
    preds, trues = [], []
    for i, (x, y, ytod) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        with _autocast(device, amp):
            out = model(x.to(device), ytod.to(device))
        preds.append(scaler.inverse(out.float()).cpu())
        trues.append(y)
    return torch.cat(preds).numpy(), torch.cat(trues).numpy()


def _save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    args = parse()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    amp = args.amp and device == "cuda"
    out_dir = args.out or f"runs/{args.dataset}/{args.spatial}_s{args.seed}"
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(f"{out_dir}/test_pred.npz"):
        log(f"{out_dir} already finished, nothing to do")
        return
    with open(f"{out_dir}/args.json", "w") as f:
        json.dump(vars(args), f, indent=1)

    paths = dataset_paths(args.dataset, args.data_dir)
    data = prepare(paths["h5"], paths["adj"])
    sc = data.scaler
    loaders = {s: DataLoader(WindowDataset(data, s), batch_size=args.batch, shuffle=(s == "train"),
                             num_workers=args.workers, drop_last=(s == "train"),
                             pin_memory=(device == "cuda"), persistent_workers=args.workers > 0)
               for s in ["train", "val", "test"]}

    model = Seq2Seq(args.spatial, data.num_nodes, data.adj, args.hidden, args.layers, args.K).to(device)
    n_params = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, args.milestones, gamma=0.1)
    gscaler = _grad_scaler(amp)

    best, bad, step, history, start_epoch = float("inf"), 0, 0, [], 1
    ckpt_path = f"{out_dir}/last.pt"
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); gscaler.load_state_dict(ck["gscaler"])
        best, bad, step, history = ck["best"], ck["bad"], ck["step"], ck["history"]
        start_epoch = ck["epoch"] + 1
        torch.set_rng_state(ck["rng_torch"]); np.random.set_state(ck["rng_np"]); random.setstate(ck["rng_py"])
        if device == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        log(f"resuming {out_dir} from epoch {start_epoch} (best val {best:.3f})")
    log(f"[{args.dataset}/{args.spatial} s{args.seed}] params={n_params:,} device={device} amp={amp}")

    stopped_early = bad >= args.patience
    for epoch in range(start_epoch, args.epochs + 1):
        if stopped_early:
            break
        if args.deadline and history:
            need = 1.15 * history[-1]["sec"] + 3 * history[-1].get("val_sec", 60) + 120
            if time.time() + need > args.deadline:
                log(f"PAUSED before epoch {epoch}: not enough time left in this session")
                sys.exit(PAUSED)
        model.train()
        t0, losses = time.time(), []
        for i, (x, y, ytod) in enumerate(loaders["train"]):
            if args.max_batches and i >= args.max_batches:
                break
            x, y, ytod = (x.to(device, non_blocking=True), y.to(device, non_blocking=True),
                          ytod.to(device, non_blocking=True))
            y_scaled = torch.where(y == 0, torch.zeros_like(y), sc.transform(y))
            tp = args.cl_decay / (args.cl_decay + math.exp(step / args.cl_decay)) if args.cl_decay > 0 else 0.0
            with _autocast(device, amp):
                out = model(x, ytod, y_scaled, teacher_p=tp)
            loss = masked_mae_loss(sc.inverse(out.float()), y)
            opt.zero_grad()
            gscaler.scale(loss).backward()
            gscaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            gscaler.step(opt)
            gscaler.update()
            losses.append(loss.item())
            step += 1
        sched.step()
        tv = time.time()
        p, t = predict(model, loaders["val"], sc, device, args.max_eval_batches, amp)
        val_mae = next(r["MAE"] for r in evaluate(p, t) if r["horizon"] == "avg" and r["regime"] == "all")
        sec = time.time() - t0
        history.append({"epoch": epoch, "train_mae": float(np.mean(losses)), "val_mae": val_mae,
                        "sec": round(sec, 1), "val_sec": round(time.time() - tv, 1)})
        log(f"epoch {epoch:3d}  train {np.mean(losses):.3f}  val {val_mae:.3f}  ({sec:.0f}s)")
        if val_mae < best:
            best, bad = val_mae, 0
            _save_atomic(model.state_dict(), f"{out_dir}/best.pt")
        else:
            bad += 1
        _save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "gscaler": gscaler.state_dict(), "epoch": epoch, "step": step, "best": best,
                      "bad": bad, "history": history, "rng_torch": torch.get_rng_state(),
                      "rng_np": np.random.get_state(), "rng_py": random.getstate(),
                      "rng_cuda": torch.cuda.get_rng_state_all() if device == "cuda" else None},
                     ckpt_path)
        if bad >= args.patience:
            log("early stopping")
            stopped_early = True

    model.load_state_dict(torch.load(f"{out_dir}/best.pt", map_location=device))
    p, t = predict(model, loaders["test"], sc, device, args.max_eval_batches, amp)
    test_rows = evaluate(p, t)
    for r in test_rows:
        if r["regime"] == "all":
            log(f"test {r['horizon']:>5}: MAE {r['MAE']:.3f}  RMSE {r['RMSE']:.3f}  MAPE {r['MAPE']:.2f}%")
    with open(f"{out_dir}/run.json", "w") as f:
        json.dump({"args": vars(args), "params": n_params, "best_val_mae": best,
                   "history": history, "test": test_rows}, f, indent=1)
    np.savez_compressed(f"{out_dir}/test_pred.npz", pred=p.astype(np.float32))  # written last = "done"
    os.remove(ckpt_path)  # optimiser state no longer needed; best.pt is kept for the attention analysis


if __name__ == "__main__":
    main()
