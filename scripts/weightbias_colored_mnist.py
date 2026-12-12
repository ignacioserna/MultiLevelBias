"""WeightBias (Level 4) on colored-MNIST populations.

The detector learns to tell, from the convolutional parameters alone, which
colour (if any) was over-represented in the training data of a model:
red-biased, green-biased, blue-biased or unbiased. It is trained on models of
partition 1 and evaluated on models of partition 2 (Table 5 of the paper). Pass
one population file per class, in the same class order, to --train and --test.

Example (severity IV, d x d-max block):
    python scripts/weightbias_colored_mnist.py --block dxd-max \\
        --train populations/5000_red_biased_IV.npy populations/5000_green_biased_IV.npy \\
                populations/5000_blue_biased_IV.npy populations/5000_unbiased_I.npy \\
        --test  populations/2000_red_biased_IV.npy populations/2000_green_biased_IV.npy \\
                populations/2000_blue_biased_IV.npy populations/2000_unbiased_IV.npy \\
        --save results/detector_IV_dxd-max.h5

Cross-severity transfer: evaluate a saved detector on populations of another
severity with --load and --test (no --train).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root, so `mlbias` imports

import argparse
import os

import numpy as np
import tensorflow as tf

from mlbias import weightbias
from mlbias.models import mnist_cnn
from mlbias.weights import load_population

DEFAULT_CLASSES = ["red_biased", "green_biased", "blue_biased", "unbiased"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", nargs="+", help="one population file per class (partition 1)")
    parser.add_argument("--test", nargs="+", required=True,
                        help="one population file per class (partition 2)")
    parser.add_argument("--class-names", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--block", default="dxd-max", choices=weightbias.BLOCKS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-models", type=int, help="use at most this many models per class for training")
    parser.add_argument("--save", help="save the trained detector (.h5)")
    parser.add_argument("--load", help="evaluate a saved detector instead of training one")
    args = parser.parse_args(argv)
    if not args.train and not args.load:
        parser.error("give --train files, or a detector to --load")
    for files in (args.train, args.test):
        if files and len(files) != len(args.class_names):
            parser.error(f"expected {len(args.class_names)} files, one per class: {args.class_names}")

    template = mnist_cnn()
    n_classes = len(args.class_names)
    x_test, y_test = weightbias.population_inputs([load_population(p) for p in args.test], template)

    if args.load:
        detector = tf.keras.models.load_model(args.load)
    else:
        rows = slice(0, args.max_models) if args.max_models else None
        x_train, y_train = weightbias.population_inputs([load_population(p) for p in args.train],
                                                        template, rows)
        print(f"Training on {len(y_train)} models, testing on {len(y_test)} models")
        detector = weightbias.detector_for(template, n_classes, block=args.block)
        detector.summary()
        detector.fit(x_train, tf.keras.utils.to_categorical(y_train, n_classes),
                     epochs=args.epochs, batch_size=args.batch_size, shuffle=True,
                     validation_data=(x_test, tf.keras.utils.to_categorical(y_test, n_classes)))
        if args.save:
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            detector.save(args.save)
            print(f"Detector saved to {args.save}")

    acc = weightbias.per_class_accuracy(detector, x_test, y_test, args.class_names)
    print("\nPer-class accuracy on the test populations:")
    for name, value in acc.items():
        print(f"  {name:>14}: {100 * value:6.2f} %")
    biased = np.isin(y_test, [i for i, c in enumerate(args.class_names) if c != "unbiased"])
    if "unbiased" in args.class_names and biased.any() and (~biased).any():
        u = args.class_names.index("unbiased")
        pred = detector.predict(x_test, batch_size=256, verbose=0).argmax(1)
        print(f"  biased vs unbiased: {100 * np.mean((pred != u) == biased):6.2f} %")


if __name__ == "__main__":
    main()
