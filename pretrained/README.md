# Pretrained models

All models are Keras 2 (TensorFlow 2.13) `.h5` files: `tf.keras.models.load_model(path)`.

## `resnet/`: face gender classifiers (Levels 2–3)

These are the five compact ResNet models analysed in Sections 5.1.1 and 5.2.1 of the paper; the architecture is `mlbias.models.resnet_face`. Each model is trained on 18,000 DiveFace images (54,000 for *Unbiased (+)*) and differs only in the demographic mix of its training data.

| File | Model in the paper | Training images (Asian / Afr.-Indian / Caucasian) | Test accuracy % (Asian / Afr.-Indian / Caucasian) |
|---|---|:-:|:-:|
| `resnet_asian_biased.h5` | Asian Biased | 16,200 / 900 / 900 | 96.84 / 94.14 / 94.45 |
| `resnet_african_indian_biased.h5` | Afr./Indian Biased | 900 / 16,200 / 900 | 93.29 / 96.86 / 95.40 |
| `resnet_caucasian_biased.h5` | Cauc. Biased | 900 / 900 / 16,200 | 94.80 / 95.21 / 97.01 |
| `resnet_unbiased.h5` | Unbiased | 6,000 / 6,000 / 6,000 | 95.50 / 95.35 / 96.11 |
| `resnet_unbiased_plus.h5` | Unbiased (+) | 18,000 / 18,000 / 18,000 | 97.47 / 97.44 / 98.17 |

Input: RGB face crops of 120×120 pixels scaled to [0, 1]. Output: softmax over (`Men`, `Women`). The 22 ReLU `Activation` layers are the layers analysed by ActivationBias (`activation_21` is the last one). The 256-d `global_average_pooling2d` output is the latent space analysed by SpaceBias.

## `weightbias/`: WeightBias detectors for tiny face models (Level 4)

These detectors classify which ethnic group a tiny gender classifier (`mlbias.models.tiny_face_cnn`) is biased towards, using only its convolutional parameters. They were trained on populations of biased tiny models (Section 4.1.3).

| File | Block | Classes |
|---|---|---|
| `faces_dxd-max.h5` | d×d-max (best block, ≈ 90 % three-way accuracy in the paper) | Asian-biased, African/Indian-biased, Caucasian-biased |
| `faces_1x1-conv.h5` | 1×1-conv | Asian-biased, African/Indian-biased, Caucasian-biased |

Inputs: the ten arrays returned by `mlbias.keras_utils.conv_layer_parameters(model)` for a tiny face model, in this order: `[kernel_1, bias_1, …, kernel_5, bias_5]`. The kernels have shapes `(5,5,3,24)`, `(3,3,24,48)`, `(3,3,48,48)`, `(3,3,48,64)` and `(3,3,64,64)`. Add a leading batch dimension:

```python
import tensorflow as tf
from mlbias.keras_utils import conv_layer_parameters
from mlbias.models import tiny_face_cnn

detector = tf.keras.models.load_model("pretrained/weightbias/faces_dxd-max.h5")
model = tiny_face_cnn()
model.load_weights("my_model.weights.h5")
probs = detector.predict([p[None] for p in conv_layer_parameters(model)])[0]
```

These models were trained on DiveFace, which is distributed for non-commercial research only.
