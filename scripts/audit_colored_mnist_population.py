"""SpaceBias (Level 2) and ActivationBias (Level 3) on a colored-MNIST population.

For every model of the population this script computes, on the colored test set:

* the clustering probabilities p_i in the layer before the classifier and the
  pairwise KS statistics between colours for several neighbourhood sizes N;
* the activation lambda of the last convolutional layer and the pairwise
  Activation Bias Indicator Lambda;
* the accuracy on each colour.

It writes one CSV row per model and prints the share of models flagged as
biased (Gamma > tau_Gamma at N = 100, Lambda > tau_Lambda).

Example:
    python scripts/audit_colored_mnist_population.py populations/5000_red_biased_IV.npy --n-models 100
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root, so `mlbias` imports

import argparse
import csv
import os

import numpy as np
import tensorflow as tf

from mlbias import activationbias, colored_mnist, spacebias
from mlbias.keras_utils import activation_layers, embedding_layer_output, inject_weights
from mlbias.models import mnist_cnn
from mlbias.weights import load_population

COLOR_NAMES = [c.capitalize() for c in colored_mnist.COLORS]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("population", help=".npy population matrix")
    parser.add_argument("--n-models", type=int, default=100, help="models audited (first rows)")
    parser.add_argument("--neighbors", type=int, nargs="+", default=list(spacebias.DEFAULT_NEIGHBORS))
    parser.add_argument("--decision-neighbors", type=int, default=100,
                        help="N used for the SpaceBias decision")
    parser.add_argument("--tau-gamma", type=float, default=spacebias.DEFAULT_THRESHOLD)
    parser.add_argument("--tau-lambda", type=float, default=activationbias.DEFAULT_THRESHOLD)
    parser.add_argument("--out", help="CSV file (default: results/<population>_audit.csv)")
    args = parser.parse_args(argv)
    if args.decision_neighbors not in args.neighbors:
        args.neighbors.append(args.decision_neighbors)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    test = colored_mnist.build_colored_mnist(x_train, y_train, x_test, y_test)["test"]
    y_onehot = tf.keras.utils.to_categorical(test.y, 10)

    # One model and one probe; every member of the population is injected in turn.
    model = mnist_cnn()
    last_conv = activation_layers(model)[-1]
    probe = tf.keras.Model(model.inputs, [embedding_layer_output(model), last_conv.output, model.output])

    population = load_population(args.population)
    n_models = min(args.n_models, len(population))
    rows = []
    for i in range(n_models):
        inject_weights(model, population[i])
        embeddings, feature_maps, probs = probe.predict(test.x, batch_size=1000, verbose=0)
        row = {"model": i}

        curve = spacebias.curve(embeddings.reshape(len(embeddings), -1), test.y, test.colors,
                                args.neighbors, compare_groups=[0, 1, 2], group_names=COLOR_NAMES)
        for n, pairs in sorted(curve.items()):
            row[f"gamma_N{n}"] = max(p.statistic for p in pairs)
            for p in pairs:
                row[f"ks_{p.group_a}-{p.group_b}_N{n}"] = p.statistic
                row[f"ks_pvalue_{p.group_a}-{p.group_b}_N{n}"] = p.pvalue

        lambdas = activationbias.lambda_from_feature_maps(feature_maps)
        ab = activationbias.detect(lambdas, test.colors, args.tau_lambda, compare_groups=[0, 1, 2],
                                   group_names=COLOR_NAMES)
        row["lambda_max"] = ab.indicator
        for p in ab.pairs:
            row[f"lambda_{p.group_a}-{p.group_b}"] = p.statistic
            row[f"theta_{p.group_a}-{p.group_b}"] = p.extra["theta"]
        for c, name in enumerate(COLOR_NAMES):
            row[f"mean_activation_{name}"] = ab.group_means[name]
            idx = test.color_index[c]
            row[f"accuracy_{name}"] = float(np.mean(probs[idx].argmax(1) == y_onehot[idx].argmax(1)))
        rows.append(row)
        print(f"model {i:4d}: Gamma(N={args.decision_neighbors}) = "
              f"{row[f'gamma_N{args.decision_neighbors}']:.4f}   Lambda = {ab.indicator:.4f}")

    out = args.out or os.path.join(
        "results", os.path.splitext(os.path.basename(args.population))[0] + "_audit.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    gamma = np.array([r[f"gamma_N{args.decision_neighbors}"] for r in rows])
    lam = np.array([r["lambda_max"] for r in rows])
    print(f"\n{n_models} models audited -> {out}")
    print(f"SpaceBias      flagged: {100 * np.mean(gamma > args.tau_gamma):5.1f} %  "
          f"(tau_Gamma = {args.tau_gamma}, N = {args.decision_neighbors})")
    print(f"ActivationBias flagged: {100 * np.mean(lam > args.tau_lambda):5.1f} %  "
          f"(tau_Lambda = {args.tau_lambda})")


if __name__ == "__main__":
    main()
