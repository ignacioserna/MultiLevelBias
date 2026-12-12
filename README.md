# Unraveling Machine Behavior by Multi-Level Bias Analysis and Detection

Official code of **"Unraveling Machine Behavior by Multi-Level Bias Analysis and Detection: Methodology and Application to Computer Vision"**, accepted in *Pattern Recognition*.

**Ignacio Serna**<sup>1</sup>, **Aythami Morales**<sup>2,3</sup>, **Julian Fierrez**<sup>2</sup>  
<sup>1</sup> Center for Humans and Machines, Max Planck Institute for Human Development, Berlin, Germany  
<sup>2</sup> BiometricsAI, Universidad Autónoma de Madrid, Spain  
<sup>3</sup> Department of Mathematics, Universidad de Las Palmas de Gran Canaria, Spain

[[arXiv:2607.07236]](https://arxiv.org/abs/2607.07236)

<p align="center"><img src="assets/taxonomy.png" width="85%" alt="Taxonomy of the effects of bias in neural networks"></p>

Bias audits usually treat a model as a black box and only compare its outputs across groups. This repository implements three detectors that look **inside** the network, one for each internal level of the taxonomy above:

| Level | Method | Inspects | Requires | Measure |
|:-:|---|---|---|---|
| 2 | **SpaceBias** (new) | the latent space that feeds the classifier | a labelled evaluation set, no training | KS test between the per-group distributions of neighbour probabilities → Γ |
| 3 | **ActivationBias** (extends [InsideBias](https://arxiv.org/abs/2004.06592)) | the activations of the convolutional layers | a labelled evaluation set, no training | Mann–Whitney U between the per-group activations → Λ = \|1 − 2θ\| |
| 4 | **WeightBias** (extends [IFBiD](https://arxiv.org/abs/2109.04374)) | the convolutional filters | a population of models with known bias to train the detector; no data at audit time | learned detector |

The methods are applied to gender classification on face images (DiveFace) and to digit classification on a colored-MNIST benchmark with controlled bias severity.

<p align="center"><img src="assets/methodology.png" width="100%" alt="Analysis of bias at four levels"></p>

## Contents

```
mlbias/                    code of the methods, imported by the notebooks and scripts
  spacebias.py             Level 2: clustering probabilities p_i, KS tests, Gamma
  activationbias.py        Level 3: activation lambda, Mann-Whitney U, Lambda
  weightbias.py            Level 4: detector architectures (7 blocks), data loading
  keras_utils.py           embeddings, activations and parameters of Keras models
  models.py                colored-MNIST CNN, tiny face CNN, compact ResNet
  colored_mnist.py         colored-MNIST partitions and biased training subsets
  training.py              training of colored-MNIST models and populations
  faces.py                 loading of face images organised in folders
  weights.py               population matrices (one flattened model per row)
  results.py               result objects returned by the detectors
notebooks/                 one notebook per level, with experiments to run and modify
scripts/                   command-line versions of the experiments of the paper
pretrained/                released face models and WeightBias detectors
populations/               description of the colored-MNIST model populations
tests/                     unit tests (no TensorFlow needed)
```

## Installation

The experiments were run with TensorFlow / Keras 2.13. The code targets **TensorFlow 2.13–2.15** (Keras 2) and Python 3.9–3.11.

```bash
conda create -n mlbias python=3.10 -y
conda activate mlbias
pip install -r requirements.txt
```

Nothing else needs to be installed: the notebooks and scripts import the `mlbias` folder of the repository directly. To use it from your own code, work from the repository root or add the repository to `PYTHONPATH`. TensorFlow 2.16 and later ship Keras 3, which the code has not been adapted to.

## The three methods

### Level 2 — SpaceBias

The latent space analysed is the input of the classification layer: the 256-d global average pooling of the ResNet, or the last dense layer of the smaller CNNs. For every sample *i*, the probability that a neighbour drawn among its *N* nearest neighbours $\mathcal{N}_i$ shares its class is

$$p_{ij} = \frac{\exp(-d_{ij})}{\sum_{k \in \mathcal{N}_i} \exp(-d_{ik})}, \qquad p_i = \sum_{j \in \mathcal{N}_i,\ c_j = c_i} p_{ij},$$

where $d_{ij}$ is the Euclidean distance between the embeddings. Groups that are poorly represented in training have more intermingled neighbourhoods, so their $p_i$ distribution moves away from 1. The distributions of every pair of groups are compared with the two-sample Kolmogorov–Smirnov test, and the largest KS statistic, **Γ**, is the bias indicator.

```python
from mlbias import spacebias

result = spacebias.detect(embeddings, labels, groups, n_neighbors=100, threshold=0.06)
print(result)            # Gamma, pairwise KS statistics and p-values, mean p_i per group
result.biased            # Gamma > threshold
spacebias.curve(embeddings, labels, groups, neighbors=(2, 5, 10, 25, 50, 100))  # KS vs N
```

### Level 3 — ActivationBias

For every image and layer, $\lambda = \max_i \bar{A}_i$ is the largest spatially averaged activation over the feature maps of the layer, taken after the activation function. Under-represented groups activate the last, task-specific layers less. For every pair of groups, the Mann–Whitney U statistic gives the probability of superiority $\theta = U/(n_1 n_2)$, and the **Activation Bias Indicator** is $\Lambda = |1 - 2\theta|$ (0: same activations, 1: fully separated).

```python
from mlbias import activationbias
from mlbias.keras_utils import activation_lambdas

lambdas = activation_lambdas(model, x)           # {layer: lambda per image}
last = list(lambdas)[-1]
result = activationbias.detect(lambdas[last], groups, threshold=0.32)
activationbias.layer_profile(lambdas, groups)    # group-average lambda per layer (Fig. 7)
```

### Level 4 — WeightBias

A detector network classifies the bias of a model from its convolutional kernels and biases alone. Each layer goes through a block, and the block outputs are concatenated and fed to a dense softmax layer. There are seven block variants: `mlp`, `1x1-conv`, `1x1-max`, `dxd-conv`, `dxd-max`, `1x1x1-max` and `dxdxc`. The best blocks (`dxd-max`, `dxd-conv`) apply the same d×d convolution to every filter of a layer and max-pool the result over the filters.

```python
import tensorflow as tf
from mlbias import weightbias
from mlbias.models import mnist_cnn
from mlbias.weights import load_population

template = mnist_cnn()
files = ["5000_red_biased_IV.npy", "5000_green_biased_IV.npy", "5000_blue_biased_IV.npy", "5000_unbiased_I.npy"]
populations = [load_population(f"populations/{f}") for f in files]
inputs, labels = weightbias.population_inputs(populations, template)
# inputs = [kernel_1, bias_1, kernel_2, bias_2, kernel_3, bias_3] of the 20,000 models

detector = weightbias.detector_for(template, n_classes=4, block="dxd-max")
detector.fit(inputs, tf.keras.utils.to_categorical(labels, 4), epochs=10, batch_size=16)
```

## Notebooks

The notebooks in [`notebooks/`](notebooks) run each level step by step on colored MNIST, plot the quantities behind each detector, and contain small experiments to modify:

| Notebook | Contents |
|---|---|
| [`level2_spacebias.ipynb`](notebooks/level2_spacebias.ipynb) | toy example of p<sub>i</sub>; p<sub>i</sub> distributions and KS statistics for models of different bias; effect of N, of the bias severity, of the evaluation-set size and of the layer analysed |
| [`level3_activationbias.ipynb`](notebooks/level3_activationbias.ipynb) | how λ is computed; λ distributions per colour; Λ, θ and the favoured group; per-layer profile with an out-of-domain control; effect of severity and of the evaluation-set size |
| [`level4_weightbias.ipynb`](notebooks/level4_weightbias.ipynb) | what the detector sees; training a detector on populations of models; comparison of block variants; accuracy vs. number of training models; cross-severity transfer |

The first two notebooks train four small models (a few minutes on a CPU) and cache them in `notebooks/cache/`. The third one uses the released populations if they are in `populations/`; otherwise it trains a small population itself. Each notebook ends with an optional section on faces, which runs once you point it to the data: DiveFace images for Levels 2 and 3, a population of tiny face models for Level 4.

```bash
pip install jupyterlab
jupyter lab notebooks/
```

## Quick start: auditing the released face models

```python
import tensorflow as tf
from mlbias import activationbias, spacebias
from mlbias.faces import GROUP_NAMES, load_face_folders
from mlbias.keras_utils import embeddings_and_lambdas

model = tf.keras.models.load_model("pretrained/resnet/resnet_caucasian_biased.h5")
x, gender, ethnicity = load_face_folders("DiveFace/Validation")   # <group>/<Men|Women>/*.jpg

embeddings, lambdas = embeddings_and_lambdas(model, x, batch_size=64)
print(spacebias.detect(embeddings, gender, ethnicity, n_neighbors=100, group_names=GROUP_NAMES))
print(activationbias.detect(lambdas[list(lambdas)[-1]], ethnicity, group_names=GROUP_NAMES))
```

Or, from the command line, with the KS curves, the per-layer profile and an optional out-of-domain control set:

```bash
python scripts/audit_face_model.py pretrained/resnet/resnet_caucasian_biased.h5 \
    --data DiveFace/Validation --ood-dir imagenet_1000
```

To audit a tiny face model with the released WeightBias detector:

```python
import tensorflow as tf
from mlbias.keras_utils import conv_layer_parameters
from mlbias.models import tiny_face_cnn

detector = tf.keras.models.load_model("pretrained/weightbias/faces_dxd-max.h5")
model = tiny_face_cnn()
model.load_weights("my_model.weights.h5")
probs = detector.predict([p[None] for p in conv_layer_parameters(model)])[0]
# probs = P(Asian-biased), P(African/Indian-biased), P(Caucasian-biased)
```

## Reproducing the experiments

### Colored MNIST

MNIST is downloaded by Keras. `colored_mnist.build_colored_mnist` rebuilds the paper's splits: a seed-42 split of the training set into two halves balanced per digit, with exactly one third of each digit in each colour. The background is coloured and the strokes stay white.

| Configuration | Red | Green | Blue |
|---|--:|--:|--:|
| Red-biased I / II / III / IV | all (≈10k) / 9,090 / 8,080 / 6,060 | 50 / 505 / 1,010 / 2,020 | 50 / 505 / 1,010 / 2,020 |
| Unbiased | 3,367 | 3,367 | 3,367 |

Green- and blue-biased configurations swap the colours.

**1. Populations.** In the paper there are 7,000 models per configuration: 5,000 on partition 1 and 2,000 on partition 2. The populations used in the paper can be downloaded instead; see [`populations/`](populations/README.md).

```bash
for p in "1 5000" "2 2000"; do set -- $p
  for c in red green blue; do for s in I II III IV; do
    python scripts/train_colored_mnist_population.py --bias $c --severity $s --partition $1 --n-models $2
  done; done
  python scripts/train_colored_mnist_population.py --bias unbiased --partition $1 --n-models $2
done
```

**2. Levels 2–3: training-free detection at scale.** This audits 100 models of a population: it computes the KS statistics for N ∈ {2, 5, 10, 25, 50, 100}, Λ of the last convolutional layer, and the accuracy per colour.

```bash
python scripts/audit_colored_mnist_population.py populations/5000_red_biased_IV.npy --n-models 100
```

**3. Level 4: WeightBias.** The detector is trained on partition 1 and tested on partition 2, with one detector per severity (four classes).

```bash
python scripts/weightbias_colored_mnist.py --block dxd-max \
    --train populations/5000_red_biased_IV.npy populations/5000_green_biased_IV.npy \
            populations/5000_blue_biased_IV.npy populations/5000_unbiased_I.npy \
    --test  populations/2000_red_biased_IV.npy populations/2000_green_biased_IV.npy \
            populations/2000_blue_biased_IV.npy populations/2000_unbiased_IV.npy \
    --save results/detector_IV.h5
```

For the cross-severity transfer, evaluate a saved detector on the populations of another severity with `--load results/detector_IV.h5 --test ...`.

### Faces (DiveFace)

DiveFace is available from [BiDAlab/DiveFace](https://github.com/BiDAlab/DiveFace) for non-commercial research. The scripts expect 120×120 face crops organised as `<split>/<group>/<class>/`, with groups `Asian`, `Black` (African/Indian in the paper) and `Caucasian`, and classes `Men` and `Women`. All splits are disjoint at the identity level.

* **ResNet models (Levels 2–3).** `scripts/train_resnet_face.py` trains a model on a folder with the demographic mix of each configuration: 16,200 / 900 / 900 images for the biased models, 6,000 per group for *Unbiased* and 18,000 per group for *Unbiased (+)*. `scripts/audit_face_model.py` runs both training-free detectors. The five trained models are in [`pretrained/resnet`](pretrained/README.md).
* **Tiny models (Level 4).** `scripts/train_tiny_face_population.py` trains a population for one condition and keeps only the models that are biased towards that group (accuracy above 0.85, and at least 5 points higher than on the other groups). `scripts/weightbias_faces.py` trains and evaluates the three-way detector, streaming the weight files from disk. Two trained detectors are in [`pretrained/weightbias`](pretrained/README.md).

## Main results

Detection of colour bias on colored MNIST: recall of biased models at a 5 % false-positive rate on unbiased models (Table 4 of the paper).

| Severity | SpaceBias (N = 100, τ<sub>Γ</sub> = 0.06) | ActivationBias (τ<sub>Λ</sub> = 0.32) |
|---|:-:|:-:|
| I (99 / 0.5 / 0.5) | 100 % | 98 % |
| II (90 / 5 / 5) | 100 % | 94 % |
| III (80 / 10 / 10) | 100 % | 84 % |
| IV (60 / 20 / 20) | 86 % | 30 % |

WeightBias, d×d-max block, per-class accuracy on unseen models (Table 5 of the paper):

| Severity | Red-biased | Green-biased | Blue-biased | Unbiased |
|---|:-:|:-:|:-:|:-:|
| I | 100.00 | 100.00 | 100.00 | 100.00 |
| II | 99.85 | 99.88 | 99.94 | 99.94 |
| III | 99.20 | 99.85 | 99.00 | 98.45 |
| IV | 94.25 | 97.80 | 93.45 | 88.05 |

On faces, the d×d-max detector identifies which ethnic group a tiny model favours with about 90 % accuracy (three classes).

## Implementation notes

* **Distances.** $d_{ij}$ is the plain Euclidean distance, as in the experiments that produced the paper's results. The ratio $p_{ij}$ is computed relative to the nearest neighbour, which gives the same values without numerical underflow. A sample is never its own neighbour.
* **Thresholds.** τ<sub>Γ</sub> = 0.06 and τ<sub>Λ</sub> = 0.32 were calibrated on colored MNIST, using unbiased models only. They depend on the domain and on the size of the evaluation set, so recalibrate them for other settings. The decision rule is *indicator > threshold*.
* **p-values** are reported for reference. Neighbouring samples share neighbours, and DiveFace has several images per identity, so nominal p-values should be read as descriptive. The detectors threshold the effect sizes Γ and Λ.
* **Layers.** By default, SpaceBias uses the input of the last `Dense` layer. ActivationBias uses the `Activation` layers that output feature maps or, when there are none, the `Conv2D` layers with a non-linear activation. Both can be overridden.
* **Reproducibility.** The colored-MNIST splits are identical to those of the paper, and the training subset of each model is drawn with the same seeds and sampling procedure. Unlike the original runs, model initialisation is also seeded, so new populations are reproducible.

## Tests

```bash
pip install pytest
pytest tests
```

The tests cover the statistical parts (SpaceBias, ActivationBias, colored-MNIST construction, population matrices), check them against the original loop implementations, and do not need TensorFlow.

## Citation

```bibtex
@article{serna2026unraveling,
  title         = {Unraveling Machine Behavior by Multi-Level Bias Analysis and Detection:
                   Methodology and Application to Computer Vision},
  author        = {Serna, Ignacio and Morales, Aythami and Fierrez, Julian},
  journal       = {Pattern Recognition},
  year          = {2026},
  eprint        = {2607.07236},
  archivePrefix = {arXiv}
}
```

Preliminary versions of the Level 3 and Level 4 methods:

```bibtex
@inproceedings{serna2021insidebias,
  title     = {{InsideBias}: Measuring Bias in Deep Networks and Application to Face Gender Biometrics},
  author    = {Serna, Ignacio and Pe{\~n}a, Alejandro and Morales, Aythami and Fierrez, Julian},
  booktitle = {25th International Conference on Pattern Recognition (ICPR)},
  pages     = {3720--3727},
  year      = {2021},
  doi       = {10.1109/ICPR48806.2021.9412443}
}

@inproceedings{serna2022ifbid,
  title     = {{IFBiD}: Inference-Free Bias Detection},
  author    = {Serna, Ignacio and DeAlcala, Daniel and Morales, Aythami and Fierrez, Julian and Ortega-Garcia, Javier},
  booktitle = {AAAI Workshop on Artificial Intelligence Safety (SafeAI)},
  series    = {CEUR Workshop Proceedings},
  volume    = {3087},
  year      = {2022}
}
```

## License

The code is released under the [MIT License](LICENSE). The face models in `pretrained/` were trained on DiveFace, which is distributed for non-commercial research only, so please respect those terms when using them.

## Contact

Ignacio Serna — serna@mpib-berlin.mpg.de
