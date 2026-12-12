"""Train the compact ResNet gender classifier on a (biased) training folder.

The training folder holds one sub-folder per class (``Men``, ``Women``) with the
demographic mix of the model, for example 16,200 Asian + 900 African/Indian +
900 Caucasian images for the Asian-biased model (90/5/5). Training follows the
original script: Adam, batch size 128, up to 100 epochs with early stopping on
the validation accuracy (patience 75), and light augmentation (shear, zoom,
horizontal flip). The best checkpoint is saved next to the final model.

Example:
    python scripts/train_resnet_face.py --train-dir data/Gender/Train/9055 \\
        --val-dir data/Gender/Validation/Asian --out models/resnet_asian_biased.h5
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root, so `mlbias` imports

import argparse
import os

import tensorflow as tf

from mlbias.faces import CLASSES
from mlbias.models import resnet_face


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", required=True, help="folder with one sub-folder per class")
    parser.add_argument("--val-dir", required=True, help="folder with one sub-folder per class")
    parser.add_argument("--out", required=True, help="output model (.h5)")
    parser.add_argument("--classes", nargs="+", default=list(CLASSES))
    parser.add_argument("--image-size", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=75)
    parser.add_argument("--no-augmentation", action="store_true")
    args = parser.parse_args(argv)

    size = (args.image_size, args.image_size)
    augmentation = {} if args.no_augmentation else dict(shear_range=0.2, zoom_range=0.2,
                                                        horizontal_flip=True)
    datagen = tf.keras.preprocessing.image.ImageDataGenerator
    train = datagen(rescale=1.0 / 255, **augmentation).flow_from_directory(
        args.train_dir, target_size=size, batch_size=args.batch_size, class_mode="categorical",
        classes=args.classes)
    val = datagen(rescale=1.0 / 255).flow_from_directory(
        args.val_dir, target_size=size, batch_size=args.batch_size, class_mode="categorical",
        classes=args.classes, shuffle=False)

    model = resnet_face(input_shape=size + (3,), n_classes=len(args.classes))
    model.summary()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    best = os.path.splitext(args.out)[0] + "_best.h5"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience),
        tf.keras.callbacks.ModelCheckpoint(best, monitor="val_accuracy", save_best_only=True),
    ]
    model.fit(train, epochs=args.epochs, validation_data=val, callbacks=callbacks)
    model.save(args.out)
    print(f"Final model: {args.out}\nBest checkpoint: {best}")


if __name__ == "__main__":
    main()
