"""Loading of face images (DiveFace) organised in folders.

The experiments use DiveFace crops resized to 120x120 and organised as::

    <root>/<group>/<class>/<image>.jpg
    e.g.  Validation/Asian/Men/0001.jpg

where the groups are the demographic groups (``Asian``, ``Black`` and
``Caucasian``; the paper calls the second one African/Indian) and the classes
are the task labels (``Men``, ``Women``).
"""

import os

import numpy as np
import tensorflow as tf

GROUPS = ("Asian", "Black", "Caucasian")
GROUP_NAMES = ("Asian", "Afr./Indian", "Caucasian")
CLASSES = ("Men", "Women")


def load_face_folders(root, groups=GROUPS, classes=CLASSES, image_size=(120, 120), batch_size=512):
    """Load every image of ``root/<group>/<class>/``.

    Images are read and resized with ``tf.keras.utils.image_dataset_from_directory``
    (as in the experiments) and kept as uint8 to save memory; the helpers of
    :mod:`mlbias.keras_utils` scale uint8 images to [0, 1] on the fly.

    Returns:
        ``(x, labels, groups)``: uint8 images ``(n, h, w, 3)``, class index of
        every image (0 = first class) and group index of every image.
    """
    xs, ys, gs = [], [], []
    for g, group in enumerate(groups):
        dataset = tf.keras.utils.image_dataset_from_directory(
            os.path.join(root, group), labels="inferred", label_mode="int",
            class_names=list(classes), image_size=image_size, batch_size=batch_size,
            shuffle=False)
        for images, labels in dataset:
            xs.append(np.clip(np.round(images.numpy()), 0, 255).astype(np.uint8))
            ys.append(labels.numpy())
            gs.append(np.full(len(labels), g))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)


def load_image_folder(folder, image_size=(120, 120), batch_size=512):
    """Load every image of a folder without labels (e.g. the ImageNet control set)."""
    dataset = tf.keras.utils.image_dataset_from_directory(
        folder, labels=None, image_size=image_size, batch_size=batch_size, shuffle=False)
    return np.concatenate([np.clip(np.round(b.numpy()), 0, 255).astype(np.uint8) for b in dataset])
