"""Multi-level bias analysis and detection in neural networks.

Code of "Unraveling Machine Behavior by Multi-Level Bias Analysis and
Detection: Methodology and Application to Computer Vision" (Pattern
Recognition).

* :mod:`mlbias.spacebias` -- Level 2, latent space (training-free).
* :mod:`mlbias.activationbias` -- Level 3, layer activations (training-free).
* :mod:`mlbias.weightbias` -- Level 4, learned parameters (learned detector).

``spacebias``, ``activationbias``, ``colored_mnist`` and ``weights`` only need
NumPy, SciPy and scikit-learn. The modules that need TensorFlow
(``keras_utils``, ``models``, ``weightbias``, ``training``, ``faces``) are
imported on first use.
"""

import importlib

from . import activationbias, colored_mnist, results, spacebias, weights

__version__ = "1.0.0"

_TENSORFLOW_MODULES = ("keras_utils", "models", "weightbias", "training", "faces")

__all__ = ["activationbias", "colored_mnist", "results", "spacebias", "weights",
           *_TENSORFLOW_MODULES]


def __getattr__(name):
    if name in _TENSORFLOW_MODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
