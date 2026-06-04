"""
model_utils.py
Definición, entrenamiento y predicción del modelo CNN para
clasificar placas colombianas (particular vs publico).

Usa Transfer Learning con MobileNetV2 (rápido y preciso).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from PIL import Image


IMG_SIZE = (128, 128)
CLASS_NAMES = ['particular', 'publico', 'no_placa']  # orden fijo


# ---------------------------------------------------------------------------
# Construcción del modelo
# ---------------------------------------------------------------------------
def build_model(num_classes: int = 3, fine_tune: bool = False) -> tf.keras.Model:
    """
    Construye una CNN basada en MobileNetV2 + cabezal personalizado.
    - Si fine_tune=False, congela la base (entrenamiento rápido).
    """
    base = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    base.trainable = fine_tune

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    # Preprocesamiento equivalente al de MobileNetV2: pasa de [0, 255] a [-1, 1]
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ---------------------------------------------------------------------------
# Preparación de tensores
# ---------------------------------------------------------------------------
def df_to_arrays(df: pd.DataFrame, class_to_idx: dict,
                 progress_callback=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Convierte un DataFrame en tensores (X, y) listos para Keras.

    progress_callback: función opcional callback(i, total) que se llama
    cada N imágenes para reportar progreso (útil para datasets grandes).
    """
    n = len(df)
    X = np.zeros((n, *IMG_SIZE, 3), dtype=np.float32)
    y = np.zeros(n, dtype=np.int32)

    for i, row in df.reset_index(drop=True).iterrows():
        img = Image.open(row['full_path']).convert('RGB').resize(IMG_SIZE)
        X[i] = np.asarray(img, dtype=np.float32)   # MobileNet preprocess está dentro del modelo
        y[i] = class_to_idx[row['label']]

        # Reportar progreso cada 50 imágenes
        if progress_callback is not None and (i % 50 == 0 or i == n - 1):
            progress_callback(i + 1, n)

    return X, y


# ---------------------------------------------------------------------------
# Entrenamiento con callback de progreso para Streamlit
# ---------------------------------------------------------------------------
class StreamlitProgressCallback(callbacks.Callback):
    """Reporta el progreso de cada época a una barra de Streamlit."""

    def __init__(self, total_epochs, progress_bar, status_text):
        super().__init__()
        self.total_epochs = total_epochs
        self.progress_bar = progress_bar
        self.status_text = status_text

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        pct = (epoch + 1) / self.total_epochs
        self.progress_bar.progress(pct)
        msg = (
            f"Época {epoch + 1}/{self.total_epochs} — "
            f"loss: {logs.get('loss', 0):.4f} | "
            f"acc: {logs.get('accuracy', 0):.4f} | "
            f"val_loss: {logs.get('val_loss', 0):.4f} | "
            f"val_acc: {logs.get('val_accuracy', 0):.4f}"
        )
        self.status_text.text(msg)


def train_model(model, X_train, y_train, X_val, y_val,
                epochs=10, batch_size=32,
                progress_bar=None, status_text=None):
    """Entrena el modelo y retorna el history."""
    cb_list = [callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)]
    if progress_bar is not None and status_text is not None:
        cb_list.append(StreamlitProgressCallback(epochs, progress_bar, status_text))

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cb_list,
        verbose=0
    )
    return history


# ---------------------------------------------------------------------------
# Predicción
# ---------------------------------------------------------------------------
def predict_image(model, image_path_or_pil, class_names) -> tuple[str, float, np.ndarray]:
    """
    Predice la clase de una imagen.
    Devuelve (clase_predicha, confianza, vector_probabilidades).
    """
    if isinstance(image_path_or_pil, (str, Path)):
        img = Image.open(image_path_or_pil).convert('RGB').resize(IMG_SIZE)
    else:
        img = image_path_or_pil.convert('RGB').resize(IMG_SIZE)

    arr = np.asarray(img, dtype=np.float32)[None, ...]
    probs = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx]), probs


def predict_batch(model, df: pd.DataFrame, class_names) -> tuple[np.ndarray, np.ndarray]:
    """Predice un DataFrame completo. Retorna (y_pred, y_pred_probs)."""
    X = np.zeros((len(df), *IMG_SIZE, 3), dtype=np.float32)
    for i, p in enumerate(df['full_path']):
        img = Image.open(p).convert('RGB').resize(IMG_SIZE)
        X[i] = np.asarray(img, dtype=np.float32)
    probs = model.predict(X, batch_size=32, verbose=0)
    preds = np.argmax(probs, axis=1)
    return preds, probs
