"""
ocr_utils.py
Reconocimiento Optico de Caracteres (OCR) para leer el texto de las placas.

Usa EasyOCR, una libreria de deep learning preentrenada que detecta y
reconoce texto en imagenes. Es INDEPENDIENTE del clasificador
particular/publico: se trata de un modelo aparte que se ejecuta sobre la
misma imagen para extraer su contenido textual.

Por que un modelo aparte:
    - El clasificador (MobileNetV2) responde a la pregunta "que tipo de
      placa es esta?" (categoria).
    - El OCR responde a la pregunta "que dice el texto de esta placa?"
      (contenido). Son tareas tecnicamente distintas.
"""

import numpy as np
import streamlit as st

# Importar EasyOCR de forma tolerante: si no esta instalado, el resto de la
# app sigue funcionando y solo la seccion de OCR queda desactivada.
try:
    import easyocr
    OCR_AVAILABLE = True
    OCR_IMPORT_ERROR = None
except ImportError as e:
    OCR_AVAILABLE = False
    OCR_IMPORT_ERROR = str(e)


@st.cache_resource(show_spinner="Cargando modelo OCR (solo la primera vez tarda ~30s)...")
def get_ocr_reader():
    """
    Crea el lector OCR. Se cachea con cache_resource para no reinicializarlo
    en cada interaccion (cargar el modelo tarda varios segundos).
    La primera vez descarga aproximadamente 100 MB de modelos preentrenados.
    """
    if not OCR_AVAILABLE:
        return None
    # Idiomas: espanol e ingles. Las placas son alfanumericas,
    # pero los nombres de ciudades estan en espanol.
    return easyocr.Reader(['es', 'en'], gpu=False, verbose=False)


def read_plate_text(pil_image):
    """
    Detecta y reconoce todos los bloques de texto en una imagen PIL.

    Retorna una lista de diccionarios con:
        - text: cadena reconocida
        - confidence: confianza (0.0 a 1.0)
        - bbox: coordenadas del bounding box
    Si EasyOCR no esta instalado, retorna None.
    """
    if not OCR_AVAILABLE:
        return None

    reader = get_ocr_reader()
    arr = np.array(pil_image.convert('RGB'))

    # readtext devuelve: [(bbox, text, confidence), ...]
    detections = reader.readtext(arr)

    return [
        {'text': text, 'confidence': float(conf), 'bbox': bbox}
        for bbox, text, conf in detections
    ]


def clean_plate_format(text: str) -> str:
    """
    Limpia el texto OCR para quedarse solo con letras, numeros y guion
    (formato tipico de placa colombiana: ABC-123).
    """
    return ''.join(c for c in text.upper() if c.isalnum() or c == '-')


def best_plate_candidate(detections):
    """
    De todas las detecciones, escoge la que mas se parece a una placa.
    Heuristica: prefiere detecciones con entre 5 y 8 caracteres alfanumericos.
    Si ninguna cumple, retorna la de mayor confianza.
    """
    if not detections:
        return None

    candidates = []
    for det in detections:
        cleaned = clean_plate_format(det['text'])
        n_alnum = sum(c.isalnum() for c in cleaned)
        # Score: penaliza largos extremos, premia confianza
        if 5 <= n_alnum <= 8:
            score = det['confidence'] * 1.5
        else:
            score = det['confidence'] * 0.5
        candidates.append((score, det, cleaned))

    candidates.sort(key=lambda x: -x[0])
    _, best_det, best_cleaned = candidates[0]
    return {
        'text_raw': best_det['text'],
        'text_clean': best_cleaned,
        'confidence': best_det['confidence'],
        'bbox': best_det['bbox'],
    }
