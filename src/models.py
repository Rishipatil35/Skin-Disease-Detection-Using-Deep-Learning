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

    if name == "densenet121":
        return tf.keras.applications.DenseNet121

    raise ValueError(f"Unsupported model: {name}")


def build_model(name: str, augment=True):
    backbone_cls = get_backbone(name)

    inputs = tf.keras.Input(
        shape=(*IMG_SIZE, 3),
        name="image"
    )

    x = augmentation_layer()(inputs) if augment else inputs

    # DenseNet expects ImageNet channel normalization; embed it in the
    # saved model so training and API inference use identical preprocessing.
    if name.lower() == "densenet121":
        x = tf.keras.layers.Rescaling(1.0 / 255.0)(x)
        x = tf.keras.layers.Normalization(
            axis=-1, mean=[0.485, 0.456, 0.406],
            variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2],
        )(x)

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