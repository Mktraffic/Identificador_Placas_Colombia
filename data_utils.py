"""
data_utils.py
Carga y preparación de datos para el clasificador de placas colombianas.
Detecta automáticamente las columnas del CSV (compatible con exportaciones
de Roboflow, datasets propios, etc).
"""

from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import streamlit as st


# Palabras candidatas para detectar columnas automáticamente
LABEL_CANDIDATES   = ['class', 'label', 'category', 'tipo', 'clase', 'etiqueta', 'target']
FILENAME_CANDIDATES = ['filename', 'file', 'image', 'imagen', 'archivo', 'name', 'nombre']

# Mapeo de etiquetas crudas → clases normalizadas (particular / publico)
LABEL_MAPPING = {
    # Particulares
    'particular': 'particular',
    'particulares': 'particular',
    'private': 'particular',
    'privada': 'particular',
    'amarilla': 'particular',
    'yellow': 'particular',
    'p': 'particular',
    # Públicas
    'publico': 'publico',
    'público': 'publico',
    'publica': 'publico',
    'pública': 'publico',
    'public': 'publico',
    'blanca': 'publico',
    'white': 'publico',
    'pb': 'publico',
    # No placa
    'no_placa': 'no_placa',
    'no placa': 'no_placa',
    'no-placa': 'no_placa',
    'sin_placa': 'no_placa',
    'sin placa': 'no_placa',
}


def detect_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Busca la primera columna cuyo nombre coincida con la lista de candidatos."""
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in cols_lower:
            return cols_lower[cand]
    return None


def normalize_label(raw: str) -> str:
    """Normaliza una etiqueta cruda al esquema {particular, publico}."""
    if pd.isna(raw):
        return 'desconocido'
    key = str(raw).strip().lower()
    return LABEL_MAPPING.get(key, key)


def load_split(split_folder: Path) -> pd.DataFrame | None:
    """
    Carga el CSV de una subcarpeta (train, valid o test) y devuelve un DataFrame
    con columnas estandarizadas: filename, label, full_path.

    Soporta DOS formatos de CSV:
    -- Formato A (clásico):
         filename, class
         img1.jpg, particular
         img2.jpg, publico

    -- Formato B (Roboflow `_classes.csv`, multi-label one-hot):
         filename, particular, publico
         img1.jpg, 1, 0
         img2.jpg, 0, 1
    """
    split_folder = Path(split_folder)
    if not split_folder.exists():
        return None

    csv_files = list(split_folder.glob('*.csv'))
    if not csv_files:
        return None

    df = pd.read_csv(csv_files[0])
    # Roboflow a veces deja espacios al inicio de los nombres de columna
    df.columns = df.columns.str.strip()

    fname_col = detect_column(df, FILENAME_CANDIDATES)
    if fname_col is None:
        fname_col = df.columns[0]

    label_col = detect_column(df, LABEL_CANDIDATES)

    # Quitar filas duplicadas por nombre de archivo
    df = df.drop_duplicates(subset=[fname_col]).copy()

    if label_col is not None:
        # -------- Formato A: una sola columna de etiqueta --------
        df_out = pd.DataFrame({
            'filename': df[fname_col].astype(str),
            'label_raw': df[label_col].astype(str),
        })
    else:
        # -------- Formato B: detectar one-hot (Roboflow _classes.csv) --------
        # Una columna es one-hot si todos sus valores son 0/1 (o True/False)
        onehot_cols = []
        for col in df.columns:
            if col == fname_col:
                continue
            try:
                vals = set(df[col].dropna().unique().tolist())
                if vals and vals.issubset({0, 1, 0.0, 1.0, True, False}):
                    onehot_cols.append(col)
            except Exception:
                pass

        if not onehot_cols:
            raise ValueError(
                f"No se detectó ni columna de etiqueta ni codificación one-hot "
                f"en {csv_files[0]}.\n"
                f"Columnas encontradas: {list(df.columns)}.\n"
                f"Renombra alguna a 'class'/'label', o asegúrate de que las "
                f"columnas de clases contengan solo 0 y 1."
            )

        # Para cada fila, la clase es el nombre de la columna donde hay un 1
        chosen = df[onehot_cols].idxmax(axis=1)
        df_out = pd.DataFrame({
            'filename': df[fname_col].astype(str),
            'label_raw': chosen.astype(str),
        })

    df_out['label'] = df_out['label_raw'].apply(normalize_label)
    df_out['full_path'] = df_out['filename'].apply(lambda x: str(split_folder / x))

    # Filtrar solo archivos que existan físicamente
    df_out['exists'] = df_out['full_path'].apply(lambda p: Path(p).is_file())
    missing = (~df_out['exists']).sum()
    if missing > 0:
        st.warning(f"⚠️ {missing} imágenes listadas en {split_folder.name}/CSV no existen en disco.")
    df_out = df_out[df_out['exists']].drop(columns=['exists']).reset_index(drop=True)

    return df_out


def load_no_plate_images(
    no_plate_folder: str,
    ratios: tuple[float, float, float] = (0.7, 0.2, 0.1),
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Carga imagenes de la carpeta No_placas y las divide en train/valid/test."""

    folder = Path(no_plate_folder)
    if not folder.exists():
        return {}

    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    images = [p for p in folder.rglob('*') if p.suffix.lower() in exts]
    if not images:
        st.warning(f"No se encontraron imagenes en {folder}")
        return {}

    rng = np.random.RandomState(seed)
    idxs = rng.permutation(len(images))
    n_total = len(images)
    n_train = int(n_total * ratios[0])
    n_valid = int(n_total * ratios[1])

    train_paths = [images[i] for i in idxs[:n_train]]
    valid_paths = [images[i] for i in idxs[n_train:n_train + n_valid]]
    test_paths = [images[i] for i in idxs[n_train + n_valid:]]

    def _to_df(paths: list[Path]) -> pd.DataFrame:
        return pd.DataFrame({
            'filename': [p.name for p in paths],
            'label_raw': ['no_placa'] * len(paths),
            'label': ['no_placa'] * len(paths),
            'full_path': [str(p) for p in paths],
        })

    return {
        'train': _to_df(train_paths),
        'valid': _to_df(valid_paths),
        'test': _to_df(test_paths),
    }


def load_dataset(root_folder: str, no_plate_folder: str | None = None) -> dict[str, pd.DataFrame]:
    """
    Carga las 3 splits del dataset. Devuelve un diccionario:
    { 'train': df, 'valid': df, 'test': df }
    """
    root = Path(root_folder)
    if not root.exists():
        raise FileNotFoundError(f"La carpeta {root_folder} no existe.")

    splits = {}
    for split_name in ['train', 'valid', 'test']:
        df = load_split(root / split_name)
        if df is not None and len(df) > 0:
            splits[split_name] = df

    if not splits:
        raise ValueError(
            f"No se encontraron datos válidos en {root_folder}. "
            f"Verifique que existan subcarpetas train/valid/test con CSV e imágenes."
        )
    if no_plate_folder:
        no_splits = load_no_plate_images(no_plate_folder)
        if no_splits:
            for split_name in ['train', 'valid', 'test']:
                if split_name in splits:
                    splits[split_name] = pd.concat(
                        [splits[split_name], no_splits.get(split_name, pd.DataFrame())],
                        ignore_index=True,
                    )
                else:
                    splits[split_name] = no_splits.get(split_name, pd.DataFrame())
        else:
            st.warning("No se pudieron cargar imagenes de No_placas.")

    return splits


def filter_target_classes(
    splits: dict[str, pd.DataFrame],
    target_classes: tuple = ('particular', 'publico', 'no_placa'),
) -> dict[str, pd.DataFrame]:
    """Filtra solo las clases objetivo (incluye no_placa)."""
    filtered = {}
    for name, df in splits.items():
        df_f = df[df['label'].isin(target_classes)].reset_index(drop=True)
        filtered[name] = df_f
    return filtered


@st.cache_data(show_spinner=False)
def load_image_array(path: str, size: tuple[int, int] = (128, 128)) -> np.ndarray:
    """Carga una imagen, la redimensiona y la devuelve como array normalizado [0,1]."""
    img = Image.open(path).convert('RGB').resize(size)
    return np.asarray(img, dtype=np.float32) / 255.0
