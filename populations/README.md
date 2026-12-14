# Colored-MNIST model populations

The colored-MNIST experiments use 91,000 trained models: 13 configurations × 7,000 models each. The configurations are red-, green- and blue-biased models at severities I–IV, plus unbiased models. These populations are too large for GitHub (≈ 10.8 GB), so they are distributed separately.

**Download:** https://doi.org/10.5281/zenodo.25195109

Put the downloaded `.npy` files in this folder; they are ignored by git.

## Files

Each file is a `float32` matrix with one trained model per row, of shape `(n_models, 29162)`. A row is the concatenation of the flattened weights of `mlbias.models.mnist_cnn`, in the order of `model.get_weights()`.

| Files | Models | Use in the paper |
|---|--:|---|
| `5000_<colour>_biased_<severity>.npy`, `5000_unbiased_I.npy` | 5,000 per configuration | partition 1: training of the WeightBias detectors; the first 100 models are used in the SpaceBias detection experiments |
| `2000_<colour>_biased_<severity>.npy`, `2000_unbiased_IV.npy` | 2,000 per configuration | partition 2: evaluation of the WeightBias detectors |
| `100_<colour>_biased_<severity>.npy`, `100_unbiased.npy` | 100 per configuration | ActivationBias detection experiments |

Here `<colour>` is `red`, `green` or `blue`, and `<severity>` is `I`, `II`, `III` or `IV`. The unbiased models are shared by all severities.

The training subsets are described in Table 3 of the paper and in `mlbias.colored_mnist`. Every model was trained for 10 epochs with batch size 32 and Adam; see `scripts/train_colored_mnist_population.py` to train new populations.

## Loading

```python
from mlbias.keras_utils import inject_weights
from mlbias.models import mnist_cnn
from mlbias.weights import load_population

population = load_population("populations/5000_red_biased_IV.npy")   # memory-mapped
model = inject_weights(mnist_cnn(), population[0])                    # a ready-to-use Keras model
```

`mlbias.weightbias.population_inputs` extracts the convolutional kernels and biases of all models directly from the matrices, without building any Keras model.
