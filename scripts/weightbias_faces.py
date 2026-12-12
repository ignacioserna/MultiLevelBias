"""WeightBias (Level 4) on populations of tiny face models.

The detector classifies which ethnic group a gender classifier is biased
towards (Asian, African/Indian or Caucasian) from its convolutional parameters
alone. Populations are weight files stored as ``<dir>/<condition>/<model>.h5``
(see ``train_tiny_face_population.py``); the detector is trained on the models
of one partition and evaluated on those of the other. Weight files are streamed
from disk, so populations of tens of thousands of models fit in memory.

Examples:
    # train and evaluate the d x d-max detector
    python scripts/weightbias_faces.py --train-dir populations_faces/train \\
        --test-dir populations_faces/test --block dxd-max --save results/faces_dxd-max.h5

    # evaluate the released detector
    python scripts/weightbias_faces.py --test-dir populations_faces/test \\
        --load pretrained/weightbias/faces_dxd-max.h5
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root, so `mlbias` imports

import argparse
import os

import numpy as np
import tensorflow as tf

from mlbias import weightbias
from mlbias.faces import GROUPS
from mlbias.models import tiny_face_cnn


def predict_sequence(detector, sequence):
    """Predicted and true classes of every model in a (non-shuffled) sequence."""
    pred, true = [], []
    for i in range(len(sequence)):
        x, y = sequence[i]
        pred.append(detector.predict_on_batch(x).argmax(1))
        true.append(y.argmax(1))
    return np.concatenate(pred), np.concatenate(true)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", help="weight files <dir>/<condition>/*.h5 (training)")
    parser.add_argument("--test-dir", required=True, help="weight files <dir>/<condition>/*.h5 (test)")
    parser.add_argument("--conditions", nargs="+", default=list(GROUPS))
    parser.add_argument("--block", default="dxd-max", choices=weightbias.BLOCKS)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-models", type=int, help="use at most this many training models per condition")
    parser.add_argument("--save", help="save the trained detector (.h5)")
    parser.add_argument("--load", help="evaluate a saved detector instead of training one")
    args = parser.parse_args(argv)
    if not args.train_dir and not args.load:
        parser.error("give --train-dir, or a detector to --load")

    template = tiny_face_cnn()
    n_classes = len(args.conditions)
    test_paths, test_labels = weightbias.list_weight_files(args.test_dir, args.conditions)
    test_seq = weightbias.WeightFileSequence(test_paths, test_labels, template, n_classes,
                                             args.batch_size, shuffle=False)

    if args.load:
        detector = tf.keras.models.load_model(args.load)
    else:
        paths, labels = weightbias.list_weight_files(args.train_dir, args.conditions)
        if args.max_models:
            keep = np.concatenate([np.where(labels == c)[0][:args.max_models] for c in range(n_classes)])
            paths, labels = [paths[i] for i in keep], labels[keep]
        print(f"Training on {len(paths)} models, testing on {len(test_paths)} models")
        train_seq = weightbias.WeightFileSequence(paths, labels, template, n_classes, args.batch_size,
                                                  shuffle=True, seed=0)
        detector = weightbias.detector_for(template, n_classes, block=args.block)
        detector.summary()
        detector.fit(train_seq, epochs=args.epochs, validation_data=test_seq)
        if args.save:
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            detector.save(args.save)
            print(f"Detector saved to {args.save}")

    pred, true = predict_sequence(detector, test_seq)
    print("\nPer-condition accuracy on the test population:")
    for c, name in enumerate(args.conditions):
        print(f"  {name:>10}-biased: {100 * np.mean(pred[true == c] == c):6.2f} %")
    print(f"  {'all':>17}: {100 * np.mean(pred == true):6.2f} %")


if __name__ == "__main__":
    main()
