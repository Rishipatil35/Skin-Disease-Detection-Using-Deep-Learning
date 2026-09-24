import tensorflow as tf
from src.config import IMG_SIZE
from src.data import augmentation_layer


def get_backbone(name: str):
    name = name.lower()

    if name == "efficientnetb0":
        return tf.keras.applications.EfficientNetB0

    if name == "efficientnetv2b0":
        return tf.keras.applications.EfficientNetV2B0

    if name == "mobilenetv3large":
        return tf.keras.applications.MobileNetV3Large

    raise ValueError(f"Unsupported model: {name}")


def build_model(name: str, augment=True):
    backbone_cls = get_backbone(name)

    inputs = tf.keras.Input(
        shape=(*IMG_SIZE, 3),
        name="image"
    )

    x = augmentation_layer()(inputs) if augment else inputs

    # No Lambda(preprocess_input) here.
    # These application models include preprocessing/rescaling.
    backbone = backbone_cls(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMG_SIZE, 3),
    )

    backbone.trainable = False

    x = backbone(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.35)(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid",
        name="risk_score"
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs,
        name=f"{name}_binary"
    )

    return model, backbone


def compile_model(model, learning_rate: float):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )