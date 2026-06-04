# Clasificador de Placas Colombianas

Prototipo en Python que entrena un modelo CNN para clasificar **placas
de carros colombianas**, distinguiendo entre **particulares** (amarillas)
y **públicas** (blancas).

La app es **dinámica**: puedes cargar datos, entrenar y predecir todo
en tiempo de ejecución desde una interfaz web local.

---

## Requisitos

- Python 3.11 o inferior
- ~2 GB de RAM libres
- Dataset organizado de la siguiente forma:

```
Placas/
├── train/
│   ├── _annotations.csv   (o el nombre que sea)
│   ├── img1.jpg
│   └── ...
├── valid/
│   ├── _annotations.csv
│   └── ...
└── test/
    ├── _annotations.csv
    └── ...
```

Cada CSV debe contener al menos:
- Una **columna de nombre de archivo** (`filename`, `file`, `image`, `archivo`, ...)
- Una **columna de clase** (`class`, `label`, `clase`, `tipo`, ...) cuyo valor sea
  algo como `particular`, `publico`, `private`, `public`, `amarilla`, `blanca`, etc.
  El sistema reconoce y normaliza estas variantes automáticamente.

---

## 🚀 Instalación

```bash
# 1. (opcional) crear entorno virtual
python -m venv .venv
source .venv/bin/activate          # Linux/Mac
# .venv\Scripts\activate            # Windows

# 2. instalar dependencias
pip install -r requirements.txt
```

---

## ▶️ Ejecución

```bash
streamlit -m streamlit run app.py
```

Abre el navegador en `http://localhost:8501`.

1. En el panel lateral, escribe la ruta absoluta a la carpeta `Placas/`
   y haz clic en **Cargar dataset**.
2. Recorre las pestañas:
   - ** Exploración** — 3 visualizaciones con análisis del dataset.
   - ** Entrenamiento** — Entrena el modelo en vivo, con barra de progreso.
   - ** Evaluación** — Métricas, matriz de confusión y predicciones visuales.
   - ** Predecir** — Sube una imagen y obtén la predicción.

---

## 🧠 Arquitectura del modelo

```
Input (128×128×3)
        ↓
MobileNetV2 (preentrenada en ImageNet, congelada)
        ↓
GlobalAveragePooling2D
        ↓
Dropout (0.3)
        ↓
Dense(64, ReLU)
        ↓
Dropout (0.2)
        ↓
Dense(2, Softmax) → [particular, publico]
```

**Justificación**: Transfer learning con MobileNetV2 reduce el tiempo de
entrenamiento a < 1 minuto en CPU, aprovechando filtros visuales ya
aprendidos. Las placas colombianas se distinguen principalmente por color
de fondo, una característica que las capas convolucionales bajas capturan
con facilidad.

---

## Visualizaciones incluidas (6 en total)

| # | Visualización | Análisis que aporta |
|---|--------------|---------------------|
| 1 | Distribución de clases por split | ¿Está balanceado el dataset? |
| 2 | Galería de muestras | Verificación visual de las clases |
| 3 | Perfil RGB por clase | Demuestra la separabilidad por color |
| 4 | Curvas de entrenamiento | ¿Hay sobreajuste? ¿Converge? |
| 5 | Matriz de confusión | ¿Qué clase confunde más el modelo? |
| 6 | Cuadrícula de predicciones | Inspección cualitativa de aciertos/errores |

---

## Estructura del proyecto

```
clasificador_placas/
├── app.py              # interfaz Streamlit
├── data_utils.py       # carga flexible de CSVs e imágenes
├── model_utils.py      # CNN, entrenamiento y predicción
├── visualizations.py   # las 6 visualizaciones
├── requirements.txt
└── README.md
```

---

## Notas

- Si el CSV tiene **bounding boxes** (formato Roboflow con `xmin, ymin, ...`)
  el sistema deduplica automáticamente por nombre de archivo.
- Para **fine-tuning** completo activa el checkbox en la pestaña de entrenamiento;
  tarda más pero suele mejorar 2-5 puntos de accuracy.
- Si tu CSV usa etiquetas en otro idioma o con prefijos raros, edita la constante
  `LABEL_MAPPING` en `data_utils.py`.
