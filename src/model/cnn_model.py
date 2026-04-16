from tensorflow.keras import Sequential
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from src.utils.config import IMAGE_SIZE


def build_cnn_model() -> Sequential:
    model = Sequential(
        [
            Input(shape=(*IMAGE_SIZE, 3)),
            Conv2D(32, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(128, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_efficientnet_model(fine_tune: bool = False) -> Model:
    """Build EfficientNetB0 transfer learning model.

    Args:
        fine_tune: If True, unfreeze top layers of the base model for fine-tuning.
    """
    base_model = EfficientNetB0(include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3))

    if fine_tune:
        # Unfreeze the top ~20 layers for fine-tuning
        base_model.trainable = True
        for layer in base_model.layers[:-20]:
            layer.trainable = False
    else:
        base_model.trainable = False

    inputs = Input(shape=(*IMAGE_SIZE, 3))

    # Feature extraction (augmentation handled by ImageDataGenerator in training)
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)

    lr = 1e-5 if fine_tune else 1e-4
    model.compile(optimizer=Adam(learning_rate=lr), loss="binary_crossentropy", metrics=["accuracy"])
    return model
