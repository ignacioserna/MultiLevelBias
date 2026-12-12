"""Train a population of biased tiny face models for WeightBias (Section 4.1.3).

Every model is trained from scratch on the training folder of one condition
(20 epochs, batch size 256, Adam) and kept only if it is actually biased
towards that group: accuracy above 0.85 on the favoured group and at least
5 points lower on each of the other groups. Kept models are saved as
``<out-dir>/<condition>/<seed>.weights.h5``.

  --train-dir  folder with Men/ and Women/ sub-folders holding the training mix
               of the condition (e.g. 12,000 Asian + 1,000 + 1,000 images)
  --val-dir    folder with one sub-folder per group (Asian/, Black/, Caucasian/),
               each with Men/ and Women/ sub-folders

Example (Asian-biased models, partition 1):
    python scripts/train_tiny_face_population.py --condition Asian \\
        --train-dir data/6-6/Train/Asian --val-dir data/6-6/Test \\
        --n-models 1000 --out-dir populations_faces/train
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root, so `mlbias` imports

import argparse
import os

import numpy as np
import tensorflow as tf
from joblib import Parallel, delayed

from mlbias.faces import CLASSES, GROUPS
from mlbias.models import tiny_face_cnn


def load_folder(folder, classes, size, max_samples=None):
    """Images (float32 in [0, 1]) and one-hot labels of ``folder/<class>/``."""
    dataset = tf.keras.utils.image_dataset_from_directory(
        folder, labels="inferred", class_names=list(classes), label_mode="categorical",
        image_size=size, batch_size=1024, shuffle=max_samples is not None, seed=0)
    xs, ys, n = [], [], 0
    for images, labels in dataset:
        xs.append(images.numpy() / 255.0)
        ys.append(labels.numpy())
        n += len(images)
        if max_samples and n >= max_samples:
            break
    x, y = np.concatenate(xs), np.concatenate(ys)
    return (x[:max_samples], y[:max_samples]) if max_samples else (x, y)


def train_member(seed, x_train, y_train, val, groups, condition, out_dir, epochs, batch_size,
                 min_accuracy, margin):
    """Train one model; save it if it is biased towards ``condition``."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(int(seed))
    model = tiny_face_cnn()
    model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

    acc = {g: model.evaluate(*val[g], verbose=0)[1] for g in groups}
    favoured = acc[condition]
    biased = favoured > min_accuracy and all(acc[g] - favoured < -margin for g in groups if g != condition)
    if biased:
        model.save_weights(os.path.join(out_dir, condition, f"{seed}.weights.h5"))
    return seed, biased, acc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--condition", required=True, help="favoured group, e.g. Asian")
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--val-dir", required=True)
    parser.add_argument("--groups", nargs="+", default=list(GROUPS))
    parser.add_argument("--classes", nargs="+", default=list(CLASSES))
    parser.add_argument("--n-models", type=int, default=1000, help="models trained (not all are kept)")
    parser.add_argument("--master-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--val-samples", type=int, default=6000, help="validation images per group")
    parser.add_argument("--min-accuracy", type=float, default=0.85)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--out-dir", default="populations_faces/train")
    args = parser.parse_args(argv)
    if args.condition not in args.groups:
        parser.error(f"--condition must be one of {args.groups}")

    size = (120, 120)
    os.makedirs(os.path.join(args.out_dir, args.condition), exist_ok=True)
    val = {g: load_folder(os.path.join(args.val_dir, g), args.classes, size, args.val_samples)
           for g in args.groups}
    x_train, y_train = load_folder(args.train_dir, args.classes, size)
    print(f"Training set: {len(x_train)} images; validation: "
          + ", ".join(f"{g} = {len(v[0])}" for g, v in val.items()))

    seeds = np.random.default_rng(args.master_seed).integers(0, 2**32 - 1, size=args.n_models)
    jobs = (delayed(train_member)(s, x_train, y_train, val, args.groups, args.condition, args.out_dir,
                                  args.epochs, args.batch_size, args.min_accuracy, args.margin)
            for s in seeds)
    kept = 0
    for seed, biased, acc in Parallel(n_jobs=args.n_jobs, return_as="generator")(jobs):
        kept += biased
        accs = ", ".join(f"{g}: {a:.3f}" for g, a in acc.items())
        print(f"seed {seed}: {accs} -> {'kept' if biased else 'discarded'}")
    print(f"{kept} of {args.n_models} models kept in {os.path.join(args.out_dir, args.condition)}")


if __name__ == "__main__":
    main()
