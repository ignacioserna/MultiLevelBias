"""Task models used in the paper (TensorFlow / Keras 2).

* :func:`mnist_cnn` -- colored-MNIST digit classifier (29,162 parameters).
* :func:`tiny_face_cnn` -- "tiny" gender classifier used to build the
  populations of face models for WeightBias (106,242 parameters).
* :func:`resnet_face` -- compact ResNet gender classifier used for the
  SpaceBias and ActivationBias analyses on faces (371,682 parameters, 22
  convolutional layers in the main path). It rebuilds the architecture of the
  released models in ``pretrained/resnet``.

All models use Glorot-uniform initialisation, the Keras default Adam
optimiser and the categorical cross-entropy loss, as in the experiments.
"""

import tensorflow as tf

layers = tf.keras.layers


def _compile(model):
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def mnist_cnn(input_shape=(28, 28, 3), n_classes=10, compile_model=True):
    """Colored-MNIST classifier: 3 convolutional layers, 29,162 parameters."""
    init = dict(kernel_initializer="glorot_uniform", bias_initializer="zeros")
    model = tf.keras.Sequential([
        layers.Conv2D(16, kernel_size=5, activation="relu", input_shape=input_shape, **init),
        layers.MaxPooling2D(),
        layers.Conv2D(32, kernel_size=3, activation="relu", **init),
        layers.MaxPooling2D(),
        layers.Conv2D(64, kernel_size=3, activation="relu", **init),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(64, activation="relu", **init),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax", **init),
    ], name="mnist_cnn")
    return _compile(model) if compile_model else model


def tiny_face_cnn(input_shape=(120, 120, 3), n_classes=2, compile_model=True):
    """Tiny gender classifier: 5 convolutional layers, 106,242 parameters."""
    model = tf.keras.Sequential([
        layers.Conv2D(24, kernel_size=5, activation="relu", input_shape=input_shape),
        layers.MaxPooling2D(),
        layers.Conv2D(48, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(48, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ], name="tiny_face_cnn")
    return _compile(model) if compile_model else model


def _bottleneck(x, filters, strides=1, projection=False):
    """Bottleneck residual block (1x1 -> 3x3 -> 1x1), stride on the 3x3."""
    f1, f2, f3 = filters
    shortcut = x

    y = layers.Conv2D(f1, 1, use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)

    y = layers.Conv2D(f2, 3, strides=strides, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)

    y = layers.Conv2D(f3, 1, use_bias=False)(y)
    if projection:
        shortcut = layers.Conv2D(f3, 1, strides=strides, use_bias=False)(x)
        y = layers.BatchNormalization()(y)
        shortcut = layers.BatchNormalization()(shortcut)
    else:
        y = layers.BatchNormalization()(y)

    y = layers.Add()([y, shortcut])
    return layers.Activation("relu")(y)


def resnet_face(input_shape=(120, 120, 3), n_classes=2, compile_model=True):
    """Compact ResNet for gender classification (Appendix A of the paper).

    Stem (7x7 conv, 32 filters) -> 3 bottleneck blocks at 30x30 (128 channels)
    -> 4 bottleneck blocks at 15x15 (256 channels) -> global average pooling
    -> dense softmax. The 22 ReLU ``Activation`` layers are the layers analysed
    by ActivationBias, and the global-average-pooling output (256-d) is the
    latent space analysed by SpaceBias.
    """
    inputs = layers.Input(shape=input_shape)
    x = layers.ZeroPadding2D(3)(inputs)
    x = layers.Conv2D(32, 7, strides=2, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.ZeroPadding2D(1)(x)
    x = layers.MaxPooling2D(3, strides=2)(x)                      # 30 x 30

    x = _bottleneck(x, (32, 32, 128), projection=True)
    for _ in range(2):
        x = _bottleneck(x, (32, 32, 128))

    x = _bottleneck(x, (64, 64, 256), strides=2, projection=True)  # 15 x 15
    for _ in range(3):
        x = _bottleneck(x, (64, 64, 256))

    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="resnet_face")
    return _compile(model) if compile_model else model


ARCHITECTURES = {
    "mnist_cnn": mnist_cnn,
    "tiny_face_cnn": tiny_face_cnn,
    "resnet_face": resnet_face,
}
