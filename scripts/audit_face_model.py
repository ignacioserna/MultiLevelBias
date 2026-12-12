"""SpaceBias (Level 2) and ActivationBias (Level 3) on a face gender classifier.

Reproduces the face analyses of Sections 5.1.1 and 5.2.1 for one model:

* p_i distributions in the layer before the classifier (for the ResNet, the
  256-d global average pooling) and pairwise KS statistics between ethnic
  groups for several neighbourhood sizes N;
* group-average activation lambda at every layer (Fig. 7), optionally with an
  out-of-domain control set (ImageNet images), and the Activation Bias
  Indicator of the last layer.

The evaluation images are expected as ``<data>/<group>/<class>/*.jpg``, e.g.
``Validation/Asian/Men/0001.jpg``.

Example:
    python scripts/audit_face_model.py pretrained/resnet/resnet_caucasian_biased.h5 \\
        --data /path/to/DiveFace/9-3/Validation --ood-dir /path/to/imagenet_1000
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root, so `mlbias` imports

import argparse
import json
import os

import numpy as np
import tensorflow as tf

from mlbias import activationbias, spacebias
from mlbias.faces import CLASSES, GROUP_NAMES, GROUPS, load_face_folders, load_image_folder
from mlbias.keras_utils import activation_lambdas, embeddings_and_lambdas


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="Keras model (.h5)")
    parser.add_argument("--data", required=True, help="folder <group>/<class>/images")
    parser.add_argument("--groups", nargs="+", default=list(GROUPS))
    parser.add_argument("--group-names", nargs="+", default=list(GROUP_NAMES))
    parser.add_argument("--classes", nargs="+", default=list(CLASSES))
    parser.add_argument("--neighbors", type=int, nargs="+", default=list(spacebias.DEFAULT_NEIGHBORS))
    parser.add_argument("--decision-neighbors", type=int, default=100)
    parser.add_argument("--tau-gamma", type=float, default=spacebias.DEFAULT_THRESHOLD)
    parser.add_argument("--tau-lambda", type=float, default=activationbias.DEFAULT_THRESHOLD)
    parser.add_argument("--ood-dir", help="optional folder of out-of-domain images (e.g. ImageNet)")
    parser.add_argument("--image-size", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", help="JSON report (default: results/<model>_audit.json)")
    args = parser.parse_args(argv)
    if len(args.group_names) != len(args.groups):
        parser.error("--group-names must have one name per group")
    size = (args.image_size, args.image_size)

    model = tf.keras.models.load_model(args.model)
    x, labels, groups = load_face_folders(args.data, args.groups, args.classes, size)
    print(f"{len(x)} images: " + ", ".join(f"{n} = {np.sum(groups == g)}"
                                           for g, n in enumerate(args.group_names)))

    embeddings, lambdas = embeddings_and_lambdas(model, x, batch_size=args.batch_size)
    report = {"model": os.path.basename(args.model), "n_images": int(len(x))}

    # ---- Level 2: SpaceBias ------------------------------------------------
    neighbors = sorted(set(args.neighbors) | {args.decision_neighbors})
    curve = spacebias.curve(embeddings, labels, groups, neighbors, group_names=args.group_names)
    print(f"\nSpaceBias - latent space of dimension {embeddings.shape[1]}")
    print("      N  " + "  ".join(f"{p.group_a}-{p.group_b} (KS / p)" for p in curve[neighbors[0]]))
    for n in neighbors:
        print(f"  {n:5d}  " + "  ".join(f"{p.statistic:.4f} / {p.pvalue:.1e}" for p in curve[n]))
    gamma = max(p.statistic for p in curve[args.decision_neighbors])
    print(f"Gamma (N = {args.decision_neighbors}) = {gamma:.4f} -> "
          f"{'BIASED' if gamma > args.tau_gamma else 'not biased'} (tau_Gamma = {args.tau_gamma})")
    report["spacebias"] = {
        "gamma": gamma, "decision_neighbors": args.decision_neighbors, "threshold": args.tau_gamma,
        "curve": {str(n): [{"pair": f"{p.group_a}-{p.group_b}", "ks": p.statistic, "pvalue": p.pvalue}
                           for p in pairs] for n, pairs in curve.items()},
    }

    # ---- Level 3: ActivationBias --------------------------------------------
    profile = activationbias.layer_profile(lambdas, groups, group_names=args.group_names)
    if args.ood_dir:
        ood = load_image_folder(args.ood_dir, size)
        for layer, lam in activation_lambdas(model, ood, batch_size=args.batch_size).items():
            profile[layer]["out-of-domain"] = float(lam.mean())
    print("\nActivationBias - group-average lambda per layer")
    columns = list(next(iter(profile.values())))
    print("  layer                  " + "  ".join(f"{c:>13}" for c in columns))
    for layer, means in profile.items():
        print(f"  {layer:<22} " + "  ".join(f"{means[c]:13.4f}" for c in columns))

    last_layer = list(lambdas)[-1]
    ab = activationbias.detect(lambdas[last_layer], groups, args.tau_lambda, group_names=args.group_names)
    print(f"\nLast layer ({last_layer}):")
    print(ab)
    report["activationbias"] = {
        "layer": last_layer, "lambda": ab.indicator, "threshold": args.tau_lambda,
        "pairs": [{"pair": f"{p.group_a}-{p.group_b}", "lambda": p.statistic, "theta": p.extra["theta"],
                   "favoured": p.extra["favoured"], "pvalue": p.pvalue} for p in ab.pairs],
        "layer_profile": profile,
    }

    out = args.out or os.path.join(
        "results", os.path.splitext(os.path.basename(args.model))[0] + "_audit.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {out}")


if __name__ == "__main__":
    main()
