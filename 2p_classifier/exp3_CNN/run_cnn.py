"""Experiment 3: leave-one-mouse-out training of an off-the-shelf CNN with a classification layer.

Each fold trains on the labeled cells of 4 mice (windows balanced by mouse and type) and scores every cell of the
held-out mouse as the mean logit over all its non-overlapping 256-frame windows. Outputs go to
exp3_CNN/results/<tag>/: lomo_predictions.csv, metrics.csv, timing.csv, fold_<mouse>_seed<k>.npz (per-cell
logits and embeddings for the plots).

Usage (gpu_env)
-----
    python exp3_CNN/run_cnn.py --model resnet1d --seeds 0 1 2
    python exp3_CNN/run_cnn.py --model resnet1d --channels spks dff neu --tag resnet1d_no_pop
    python exp3_CNN/run_cnn.py --model resnet18_spec_pretrained --channels spks pop neu --steps 1000
    python exp3_CNN/run_cnn.py --model inception --window 128 --batch 256 --kernels 19 9 5 --tag inception_w128
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE), str(HERE.parent / "utils")]
from lomo_torch import WindowData, lomo_metrics, run_lomo, train_classifier  # noqa: E402
from models import make_model  # noqa: E402
from signal_windows import CHANNELS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        choices=["resnet1d", "inception", "resnet18_spec_pretrained", "resnet18_spec_scratch"])
    parser.add_argument("--channels", nargs="+", default=list(CHANNELS), choices=list(CHANNELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--window", type=int, default=256, help="window length in frames")
    parser.add_argument("--batch", type=int, default=128, help="windows per training batch")
    parser.add_argument("--kernels", nargs=3, type=int, default=None, help="InceptionTime kernel lengths")
    parser.add_argument("--save-models", action="store_true", help="save each fold's state dict to <tag>/models/")
    args = parser.parse_args()
    tag = args.tag or args.model
    out_dir = HERE / "results" / tag

    data = WindowData(args.channels, args.window)
    print(f"[{tag}] model {args.model}, channels {args.channels}, window {args.window}, batch {args.batch}, "
          f"kernels {args.kernels or 'default'}, {args.steps} steps, seeds {args.seeds}", flush=True)
    train = lambda model, d, ids, seed: train_classifier(model, d, ids, args.steps, seed, batch=args.batch,  # noqa: E731
                                                         lr=args.lr)
    pred = run_lomo(tag, lambda: make_model(args.model, len(args.channels), args.kernels), data, train, args.seeds,
                    out_dir, save_models=args.save_models)

    met = lomo_metrics(pred)
    if len(args.seeds) > 1:                                    # ensemble: mean logit over seeds
        ens = pred.groupby(["mouse_id", "unit_id", "y"], as_index=False)["logit"].mean().assign(seed="ensemble")
        met = pd.concat([met, lomo_metrics(ens)], ignore_index=True)
    met.insert(0, "model", tag)
    met.to_csv(out_dir / "metrics.csv", index=False)
    pd.set_option("display.width", 220)
    print(met.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
