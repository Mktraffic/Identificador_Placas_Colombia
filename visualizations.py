"""
visualizations.py
Funciones de visualización para el clasificador de placas colombianas.
Estilo cohesivo: paleta amarillo/blanco (los colores reales de las placas).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
from sklearn.metrics import confusion_matrix
from PIL import Image

# Paleta del proyecto: tonos de las placas reales colombianas
PALETTE = {
    'particular': '#F5C518',   # amarillo placa particular
    'publico':    '#E5E5E5',   # blanco/gris placa pública
    'no_placa':   '#90A4AE',   # gris neutro para negativos
    'accent':     '#1A1A1A',   # negro (texto placa)
    'highlight':  '#D32F2F',   # rojo de errores
    'support':    '#2E7D32',   # verde de aciertos
}

# Estilo global
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#444',
    'axes.labelcolor': '#222',
    'xtick.color': '#444',
    'ytick.color': '#444',
})


def _class_palette(classes):
    """Devuelve la paleta correspondiente a una lista ordenada de clases."""
    return [PALETTE.get(c, '#888888') for c in classes]


# ---------------------------------------------------------------------------
# 1. Distribución de clases por split
# ---------------------------------------------------------------------------
def plot_class_distribution(splits: dict[str, pd.DataFrame]):
    """Barras agrupadas mostrando # de imágenes por clase y split."""
    rows = []
    for split_name, df in splits.items():
        counts = df['label'].value_counts()
        for cls, n in counts.items():
            rows.append({'split': split_name, 'clase': cls, 'cantidad': n})
    summary = pd.DataFrame(rows)

    # Si no hay datos, devolver una figura vacía con mensaje
    if len(summary) == 0:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.text(0.5, 0.5, 'Sin datos para visualizar',
                ha='center', va='center', fontsize=13, color='#888')
        ax.axis('off')
        return fig, summary

    fig, ax = plt.subplots(figsize=(8, 4.5))
    classes_present = sorted(summary['clase'].unique())
    palette = _class_palette(classes_present)
    sns.barplot(
        data=summary, x='split', y='cantidad', hue='clase',
        palette=palette, edgecolor='black', linewidth=0.8, ax=ax
    )
    ax.set_title('Distribución de clases por split', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Split del dataset')
    ax.set_ylabel('Número de imágenes')
    ax.legend(title='Clase', loc='upper right', frameon=False)

    # Etiquetas encima de cada barra
    for container in ax.containers:
        ax.bar_label(container, fontsize=9, padding=2)

    plt.tight_layout()
    return fig, summary


# ---------------------------------------------------------------------------
# 2. Galería de muestras
# ---------------------------------------------------------------------------
def plot_sample_grid(df: pd.DataFrame, n_per_class: int = 4, title='Muestras del dataset'):
    """Cuadrícula de imágenes de ejemplo por clase."""
    classes = sorted(df['label'].unique())
    n_classes = len(classes)

    fig, axes = plt.subplots(n_classes, n_per_class, figsize=(n_per_class * 2.5, n_classes * 2.5))
    if n_classes == 1:
        axes = np.array([axes])
    if n_per_class == 1:
        axes = axes.reshape(-1, 1)

    for r, cls in enumerate(classes):
        sample = df[df['label'] == cls].sample(min(n_per_class, len(df[df['label'] == cls])),
                                                random_state=42)
        for c in range(n_per_class):
            ax = axes[r, c]
            ax.axis('off')
            if c < len(sample):
                row = sample.iloc[c]
                try:
                    img = Image.open(row['full_path']).convert('RGB')
                    ax.imshow(img)
                except Exception:
                    ax.text(0.5, 0.5, '⚠️ error', ha='center', va='center')
            if c == 0:
                color = PALETTE.get(cls, '#888')
                ax.text(-0.15, 0.5, cls.upper(), transform=ax.transAxes,
                        rotation=90, va='center', ha='center',
                        fontweight='bold', fontsize=11, color=color)

    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Curvas de entrenamiento
# ---------------------------------------------------------------------------
def plot_training_history(history):
    """Curvas de loss y accuracy para train y validation."""
    h = history.history
    epochs = range(1, len(h['loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, h['loss'], 'o-', color=PALETTE['accent'], label='train', linewidth=2)
    ax1.plot(epochs, h['val_loss'], 's--', color=PALETTE['highlight'], label='validation', linewidth=2)
    ax1.set_title('Pérdida (Loss)', fontweight='bold')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Loss')
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.25)

    ax2.plot(epochs, h['accuracy'], 'o-', color=PALETTE['accent'], label='train', linewidth=2)
    ax2.plot(epochs, h['val_accuracy'], 's--', color=PALETTE['support'], label='validation', linewidth=2)
    ax2.set_title('Exactitud (Accuracy)', fontweight='bold')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Accuracy')
    ax2.set_ylim(0, 1.05)
    ax2.legend(frameon=False)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Matriz de confusión
# ---------------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, class_names):
    """Heatmap de la matriz de confusión normalizada."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm_norm, annot=cm, fmt='d',
        cmap=sns.light_palette(PALETTE['particular'], as_cmap=True),
        xticklabels=class_names, yticklabels=class_names,
        cbar_kws={'label': 'Proporción'},
        linewidths=0.5, linecolor='#999',
        ax=ax
    )
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Etiqueta real')
    ax.set_title('Matriz de Confusión', fontweight='bold', pad=10)
    plt.tight_layout()
    return fig, cm


# ---------------------------------------------------------------------------
# 5. Análisis de color promedio por clase (perfil RGB)
# ---------------------------------------------------------------------------
def plot_color_profile(df: pd.DataFrame, max_per_class: int = 40):
    """
    Histograma de los canales R, G, B promediados para cada clase.
    Útil para mostrar que las placas particulares (amarillas) tienen
    perfiles RGB muy distintos a las públicas (blancas).
    """
    classes = sorted(df['label'].unique())
    fig, axes = plt.subplots(1, len(classes), figsize=(5 * len(classes), 4), sharey=True)
    if len(classes) == 1:
        axes = [axes]

    summary_rows = []
    for ax, cls in zip(axes, classes):
        sub = df[df['label'] == cls].sample(min(max_per_class, len(df[df['label'] == cls])),
                                             random_state=42)
        hist_r = np.zeros(256); hist_g = np.zeros(256); hist_b = np.zeros(256)
        for p in sub['full_path']:
            try:
                img = np.asarray(Image.open(p).convert('RGB').resize((64, 64)))
                hist_r += np.histogram(img[:, :, 0], bins=256, range=(0, 256))[0]
                hist_g += np.histogram(img[:, :, 1], bins=256, range=(0, 256))[0]
                hist_b += np.histogram(img[:, :, 2], bins=256, range=(0, 256))[0]
            except Exception:
                pass

        # normalizar
        total = hist_r.sum() + 1e-9
        hist_r /= total; hist_g /= total; hist_b /= total

        ax.plot(hist_r, color='#D32F2F', label='R', linewidth=1.5)
        ax.plot(hist_g, color='#2E7D32', label='G', linewidth=1.5)
        ax.plot(hist_b, color='#1976D2', label='B', linewidth=1.5)
        ax.fill_between(range(256), hist_r, alpha=0.15, color='#D32F2F')
        ax.fill_between(range(256), hist_g, alpha=0.15, color='#2E7D32')
        ax.fill_between(range(256), hist_b, alpha=0.15, color='#1976D2')
        ax.set_title(f'Perfil RGB — {cls}', fontweight='bold')
        ax.set_xlabel('Intensidad de píxel')
        ax.set_ylabel('Frecuencia normalizada')
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)

        # promedios para tabla resumen
        mean_r = (np.arange(256) * hist_r).sum()
        mean_g = (np.arange(256) * hist_g).sum()
        mean_b = (np.arange(256) * hist_b).sum()
        summary_rows.append({'clase': cls,
                             'R_promedio': round(mean_r, 1),
                             'G_promedio': round(mean_g, 1),
                             'B_promedio': round(mean_b, 1)})

    plt.tight_layout()
    return fig, pd.DataFrame(summary_rows)


# ---------------------------------------------------------------------------
# 6. Predicciones del modelo sobre muestras
# ---------------------------------------------------------------------------
def plot_predictions_grid(df: pd.DataFrame, y_pred, y_pred_probs, class_names,
                          n: int = 8):
    """
    Cuadrícula con las predicciones del modelo sobre n muestras.
    Borde verde si acierta, rojo si falla. Muestra la confianza.
    """
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes

    idxs = np.random.RandomState(7).choice(len(df), size=min(n, len(df)), replace=False)

    label_to_idx = {c: i for i, c in enumerate(class_names)}

    for ax_i, idx in enumerate(idxs):
        ax = axes[ax_i]
        row = df.iloc[idx]
        true_idx = label_to_idx.get(row['label'], -1)
        pred_idx = y_pred[idx]
        conf = y_pred_probs[idx, pred_idx]

        is_correct = (pred_idx == true_idx)
        border = PALETTE['support'] if is_correct else PALETTE['highlight']
        mark = '✓' if is_correct else '✗'

        try:
            img = Image.open(row['full_path']).convert('RGB')
            ax.imshow(img)
        except Exception:
            ax.text(0.5, 0.5, 'error', ha='center', va='center')

        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(border)
            spine.set_linewidth(3)

        title = f"{mark} pred: {class_names[pred_idx]} ({conf:.0%})\nreal: {row['label']}"
        ax.set_title(title, fontsize=9, color=border, fontweight='bold')

    # Apagar ejes sobrantes
    for k in range(len(idxs), len(axes)):
        axes[k].axis('off')

    fig.suptitle('Predicciones del modelo sobre muestras de test',
                 fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig
