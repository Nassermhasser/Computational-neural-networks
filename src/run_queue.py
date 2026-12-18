"""Run a list of training jobs one after another on one GPU.

    python -m src.run_queue --gpu 0 --jobs '[{"dataset": "metr-la", "spatial": "gat", "seed": 1}]' --deadline 1733100000

Finished jobs (test_pred.npz present) are skipped; unfinished ones resume from last.pt.
If a job exits with PAUSED (75) the queue stops, because the session is about to run out of time.
Each job's output goes to runs/<dataset>/<spatial>_s<seed>/train.log.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

# Training settings per dataset. METR-LA must match the seed-0 Colab runs exactly.
SETTINGS = {
    "metr-la": ["--epochs", "60", "--patience", "10", "--milestones", "20", "30", "40"],
    "pems-bay": ["--epochs", "30", "--patience", "10", "--milestones", "15", "25", "--amp"],
}
PAUSED = 75


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", default="0")
    p.add_argument("--jobs", required=True, help="JSON list of {dataset, spatial, seed}")
    p.add_argument("--deadline", type=float, default=0)
    p.add_argument("--runs", default="runs")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--extra", default="", help="extra args for every job (e.g. for a smoke test)")
    args = p.parse_args()

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONUNBUFFERED="1")
    for job in json.loads(args.jobs):
        out = f"{args.runs}/{job['dataset']}/{job['spatial']}_s{job['seed']}"
        if os.path.exists(f"{out}/test_pred.npz"):
            print(f"[gpu {args.gpu}] skip {out} (finished)", flush=True)
            continue
        if args.deadline and time.time() > args.deadline - 20 * 60:
            print(f"[gpu {args.gpu}] no time left to start {out}", flush=True)
            sys.exit(PAUSED)
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, "-m", "src.train", "--dataset", job["dataset"], "--data_dir", args.data_dir,
               "--spatial", job["spatial"], "--seed", str(job["seed"]), "--out", out,
               "--deadline", str(args.deadline), *SETTINGS[job["dataset"]], *args.extra.split()]
        print(f"[gpu {args.gpu}] start {out}", flush=True)
        with open(f"{out}/train.log", "a") as logf:
            rc = subprocess.call(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        print(f"[gpu {args.gpu}] {out} exited with code {rc}", flush=True)
        if rc == PAUSED:
            sys.exit(PAUSED)


if __name__ == "__main__":
    main()
