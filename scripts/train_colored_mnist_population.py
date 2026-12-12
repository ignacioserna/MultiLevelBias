"""Train a population of colored-MNIST models with the same training distribution.

Each model is trained on its own random subset of one partition (Table 3 of the
paper): 10 epochs, batch size 32, Adam. The population is saved as a float32
matrix with one flattened model per row (``n_models x 29,162``), named
``<n_models>_<configuration>.npy`` like the released populations.

Examples:
    # 5,000 red-biased models of severity II on partition 1
    python scripts/train_colored_mnist_population.py --bias red --severity II --partition 1 --n-models 5000

    # 2,000 unbiased models on partition 2
    python scripts/train_colored_mnist_population.py --bias unbiased --partition 2 --n-models 2000
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root, so `mlbias` imports

import argparse
import os

import numpy as np
import tensorflow as tf

from mlbias import colored_mnist
from mlbias.training import train_colored_mnist_population


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bias", required=True, choices=list(colored_mnist.COLORS) + ["unbiased"],
                        help="majority colour, or 'unbiased'")
    parser.add_argument("--severity", choices=list(colored_mnist.SEVERITIES),
                        help="I (99/0.5/0.5), II (90/5/5), III (80/10/10) or IV (60/20/20)")
    parser.add_argument("--partition", type=int, choices=[1, 2], default=1)
    parser.add_argument("--n-models", type=int, default=5000)
    parser.add_argument("--master-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel workers (-1: all cores)")
    parser.add_argument("--out", help="output file (default: populations/<n_models>_<configuration>.npy)")
    args = parser.parse_args(argv)
    if args.bias != "unbiased" and args.severity is None:
        parser.error("--severity is required for a biased configuration")

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    split = colored_mnist.build_colored_mnist(x_train, y_train, x_test, y_test)[f"p{args.partition}"]

    counts = colored_mnist.configuration_counts(args.bias, args.severity)
    name = colored_mnist.configuration_name(args.bias, args.severity)
    shown = ["all" if c is None else c for c in counts]
    print(f"{name}: training images per colour (red, green, blue) = {shown}, partition {args.partition}")

    matrix = train_colored_mnist_population(split, counts, args.n_models, args.master_seed,
                                            args.epochs, args.batch_size, args.n_jobs)

    path = args.out or os.path.join("populations", f"{args.n_models}_{name}.npy")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.save(path, matrix)
    print(f"Saved {matrix.shape[0]} models ({matrix.shape[1]} parameters each) to {path}")


if __name__ == "__main__":
    main()
