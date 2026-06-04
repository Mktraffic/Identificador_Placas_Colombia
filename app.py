"""
app.py - Aplicacion principal Streamlit
Clasificador de placas vehiculares colombianas: particular vs publico.

Ejecutar con:
    streamlit -m run app.py
"""

from pathlib import Path
import io
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics import classification_report, accuracy_score

import data_utils as du
import model_utils as mu
import visualizations as viz
import ocr_utils as ocr


# ---------------------------------------------------------------------------
# Configuracion general
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Clasificador de Placas Colombianas",
    layout="wide",
)

# Tema visual: tonos sobrios, alto contraste, compatibilidad con modo oscuro
st.markdown(
    """
    <style>
    .main h1 {
        color: inherit;
        border-bottom: 3px solid #B8860B;
        padding-bottom: 8px;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: #B8860B !important;
        color: #FFFFFF !important;
    }
    /* Caja de analisis - texto oscuro forzado para legibilidad en cualquier tema */
    .analysis-box {
        background: #FFFBEB;
        color: #1A1A1A !important;
        padding: 14px 18px;
        border-radius: 8px;
        border-left: 5px solid #B8860B;
        margin: 8px 0;
        line-height: 1.55;
    }
    .analysis-box b, .analysis-box strong { color: #000000 !important; }
    .analysis-box .label {
        text-transform: uppercase;
        font-size: 0.78em;
        letter-spacing: 0.08em;
        color: #5C4A00 !important;
        font-weight: 700;
        margin-bottom: 6px;
        display: block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def analysis_block(body_html: str, label: str = "Analisis"):
    """Inserta una caja de analisis con texto oscuro garantizado."""
    st.markdown(
        f"""
        <div class="analysis-box">
            <span class="label">{label}</span>
            {body_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


st.title("Clasificador de Placas Vehiculares Colombianas")
st.caption(
    "Modelo de clasificacion multiclase: particular, publico y no_placa "
)


# ---------------------------------------------------------------------------
# Estado de sesion
# ---------------------------------------------------------------------------
def init_state():
    defaults = {
        'splits': None,
        'model': None,
        'history': None,
        'X_train': None, 'y_train': None,
        'X_val': None,   'y_val': None,
        'X_test': None,  'y_test': None,
        'class_names': mu.CLASS_NAMES,
        'class_to_idx': {c: i for i, c in enumerate(mu.CLASS_NAMES)},
        'test_predictions': None,
        'test_probs': None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
init_state()


# ---------------------------------------------------------------------------
# Sidebar - configuracion del dataset
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuracion")
    dataset_path = st.text_input(
        "Ruta a la carpeta del dataset",
        value=str(Path.cwd() / "Placas"),
        help="Debe contener subcarpetas train/, valid/ y test/ con un CSV en cada una."
    )
    include_no_placa = st.checkbox("Incluir clase no_placa", value=True)
    no_placas_path = st.text_input(
        "Ruta a la carpeta No_placas",
        value=str(Path.cwd() / "No_placas"),
        help="Carpeta con imagenes aleatorias para la clase negativa.",
    )
    st.markdown("---")
    if st.button("Cargar dataset", type="primary", use_container_width=True):
        try:
            with st.spinner("Leyendo CSVs y verificando imagenes..."):
                no_placas_folder = no_placas_path if include_no_placa else None
                splits_raw = du.load_dataset(dataset_path, no_placas_folder)
                raw_labels = set()
                for df in splits_raw.values():
                    raw_labels.update(df['label_raw'].unique())
                    raw_labels.update(df['label'].unique())
                splits = du.filter_target_classes(splits_raw)
                st.session_state.splits = splits

            total = sum(len(d) for d in splits.values())
            if total == 0:
                st.session_state.splits = None
                st.error(
                    "Se leyo el CSV pero ninguna etiqueta coincide con 'particular' "
                    "ni 'publico' despues de normalizar.\n\n"
                    f"Etiquetas encontradas en tus CSV: {sorted(raw_labels)}\n\n"
                    "Edita el diccionario LABEL_MAPPING en data_utils.py y agrega "
                    "tus nombres mapeandolos a 'particular' o 'publico'."
                )
            else:
                st.success(f"Dataset cargado: {total} imagenes totales.")
                st.caption(f"Etiquetas detectadas: {sorted(raw_labels)}")
        except Exception as e:
            st.error(str(e))
    st.markdown("---")
    st.caption("Clases objetivo: particular, publico, no_placa")
    if st.session_state.splits is not None:
        for n, df in st.session_state.splits.items():
            st.write(f"- {n}: **{len(df)}** imagenes")


# ---------------------------------------------------------------------------
# Tabs principales
# ---------------------------------------------------------------------------
tab_overview, tab_train, tab_eval, tab_predict = st.tabs(
    ["Exploracion", "Entrenamiento", "Evaluacion", "Prediccion"]
)


# ===========================================================================
# TAB 1 - Exploracion del dataset
# ===========================================================================
with tab_overview:
    st.header("Exploracion del dataset")

    if st.session_state.splits is None:
        st.info("Carga el dataset desde el panel lateral para empezar.")
    else:
        splits = st.session_state.splits

        # --- VISUALIZACION 1: distribucion de clases -----------------------
        st.subheader("1. Distribucion de clases por split")
        fig1, summary_df = viz.plot_class_distribution(splits)
        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.pyplot(fig1, use_container_width=True)
        with col_b:
            st.markdown("**Resumen numerico**")
            pivot = summary_df.pivot(index='split', columns='clase', values='cantidad').fillna(0).astype(int)
            st.dataframe(pivot, use_container_width=True)
            total = int(pivot.sum().sum())
            balanced_ratio = pivot.min().min() / max(pivot.max().max(), 1)
            verdict = ("Dataset balanceado." if balanced_ratio > 0.6
                       else "Dataset desbalanceado: considerar oversampling o class_weight.")
            analysis_block(
                f"Total: <b>{total}</b> imagenes. "
                f"Ratio de balance min/max = <b>{balanced_ratio:.2f}</b>.<br>"
                f"{verdict}"
            )

        st.markdown("---")

        # --- VISUALIZACION 2: galeria de muestras --------------------------
        st.subheader("2. Muestras representativas")
        split_for_samples = st.selectbox("Mostrar muestras de:", list(splits.keys()), index=0)
        n_per_class = st.slider("Muestras por clase", 2, 8, 4)
        fig2 = viz.plot_sample_grid(splits[split_for_samples], n_per_class=n_per_class,
                                     title=f'Muestras del split: {split_for_samples}')
        st.pyplot(fig2, use_container_width=True)
        analysis_block(
            "Las placas <b>particulares</b> tienen fondo amarillo (Pantone amarillo segun "
            "norma RAD 14250) mientras que las <b>publicas</b> son blancas. Esta distincion "
            "cromatica es la principal senal que el modelo aprovecha para clasificar."
        )

        st.markdown("---")

        # --- VISUALIZACION 3: perfil de color RGB --------------------------
        st.subheader("3. Perfil de color RGB por clase")
        st.caption("Histograma promedio del canal Rojo, Verde y Azul en cada clase.")
        combined = pd.concat([splits.get('train', pd.DataFrame()),
                              splits.get('valid', pd.DataFrame())], ignore_index=True)
        with st.spinner("Calculando histogramas de color..."):
            fig3, color_summary = viz.plot_color_profile(combined, max_per_class=40)
        st.pyplot(fig3, use_container_width=True)
        col_c, col_d = st.columns([1, 1])
        with col_c:
            st.markdown("**Intensidad media por canal (0-255)**")
            st.dataframe(color_summary, use_container_width=True, hide_index=True)
        with col_d:
            try:
                p = color_summary[color_summary['clase'] == 'particular'].iloc[0]
                u = color_summary[color_summary['clase'] == 'publico'].iloc[0]
                diff_b = p['B_promedio'] - u['B_promedio']
                analysis_txt = (
                    f"Particulares: R={p['R_promedio']}, G={p['G_promedio']}, B={p['B_promedio']} "
                    f"(canal B mucho mas bajo, lo que confirma tono amarillo). "
                    f"Publicas: R={u['R_promedio']}, G={u['G_promedio']}, B={u['B_promedio']} "
                    f"(canales equilibrados, tono blanco/gris). "
                    f"Diferencia en canal azul: aproximadamente {diff_b:.0f} puntos."
                )
            except Exception:
                analysis_txt = "Analisis disponible cuando ambas clases esten presentes."
            analysis_block(
                f"{analysis_txt}<br>Esta separacion cromatica justifica usar un modelo "
                f"basado en color y textura (CNN) en lugar de uno basado solo en forma."
            )


# ===========================================================================
# TAB 2 - Entrenamiento
# ===========================================================================
with tab_train:
    st.header("Entrenamiento del modelo")

    if st.session_state.splits is None:
        st.info("Primero carga el dataset.")
    else:
        

        # ----- Aviso de memoria para datasets grandes -----
        n_train_total = len(st.session_state.splits.get('train', []))
        ram_mb = (n_train_total * 128 * 128 * 3 * 4) / (1024 ** 2)
        if ram_mb > 300:
            st.warning(
                f"El conjunto de entrenamiento tiene **{n_train_total}** imagenes. "
                f"Cargarlas todas consumira aproximadamente **{ram_mb:.0f} MB de RAM** "
                f"solo para los tensores (mas el espacio de TensorFlow). Si el equipo "
                f"tiene poca memoria, usar el submuestreo balanceado de abajo."
            )

        # ----- Submuestreo balanceado -----
        st.markdown("##### Tamano del conjunto de entrenamiento")
        use_subsample = st.checkbox(
            "Submuestrear (recomendado para mas de 1000 imagenes)",
            value=(n_train_total > 1000),
        )
        if use_subsample:
            max_samples = st.slider(
                "Imagenes maximas de train (se balancearan entre clases)",
                min_value=100,
                max_value=min(n_train_total, 5000),
                value=min(800, n_train_total),
                step=100,
            )
        else:
            max_samples = n_train_total

        st.markdown("##### Hiperparametros")
        col1, col2 = st.columns(2)
        with col1:
            epochs = st.number_input("Epocas", 1, 50, 8)
        with col2:
            batch_size = st.number_input("Batch size", 8, 128, 32, step=8)

        if st.button("Entrenar modelo", type="primary"):
            splits = st.session_state.splits
            class_to_idx = st.session_state.class_to_idx

            train_df = splits['train']

            # Submuestreo balanceado por clase (loop explicito por compatibilidad con pandas 3.0)
            if use_subsample and len(train_df) > max_samples:
                n_classes = max(1, train_df['label'].nunique())
                per_class = max(1, max_samples // n_classes)
                samples = []
                for label_val, group in train_df.groupby('label'):
                    n = min(len(group), per_class)
                    samples.append(group.sample(n, random_state=42))
                train_df = pd.concat(samples, ignore_index=True)
                st.info(f"Submuestreado a **{len(train_df)}** imagenes balanceadas entre clases.")

            # Barras de progreso para la carga de tensores
            st.markdown("**Cargando imagenes en memoria...**")
            prog_load = st.progress(0.0)
            status_load = st.empty()

            def make_callback(name):
                def cb(i, n):
                    prog_load.progress(i / n)
                    status_load.text(f"{name}: {i}/{n} imagenes cargadas")
                return cb

            X_tr, y_tr = mu.df_to_arrays(train_df, class_to_idx,
                                          progress_callback=make_callback("train"))
            X_va, y_va = mu.df_to_arrays(splits['valid'], class_to_idx,
                                          progress_callback=make_callback("valid"))
            if 'test' in splits:
                X_te, y_te = mu.df_to_arrays(splits['test'], class_to_idx,
                                              progress_callback=make_callback("test"))
            else:
                X_te, y_te = None, None

            prog_load.empty()
            status_load.empty()
            st.success(f"Tensores listos: train={X_tr.shape}, valid={X_va.shape}")

            model = mu.build_model(num_classes=len(mu.CLASS_NAMES), fine_tune=False)

            with st.expander("Ver resumen del modelo"):
                buf = io.StringIO()
                model.summary(print_fn=lambda x: buf.write(x + "\n"))
                st.code(buf.getvalue())

            progress_bar = st.progress(0.0)
            status_text = st.empty()

            history = mu.train_model(
                model, X_tr, y_tr, X_va, y_va,
                epochs=epochs, batch_size=batch_size,
                progress_bar=progress_bar, status_text=status_text
            )

            st.session_state.model = model
            st.session_state.history = history
            st.session_state.X_train, st.session_state.y_train = X_tr, y_tr
            st.session_state.X_val,   st.session_state.y_val   = X_va, y_va
            st.session_state.X_test,  st.session_state.y_test  = X_te, y_te
            st.session_state.test_predictions = None

            st.success("Entrenamiento finalizado.")

        # --- VISUALIZACION 4: curvas de entrenamiento ----------------------
        if st.session_state.history is not None:
            st.subheader("4. Curvas de entrenamiento")
            fig4 = viz.plot_training_history(st.session_state.history)
            st.pyplot(fig4, use_container_width=True)

            h = st.session_state.history.history
            final_acc = h['accuracy'][-1]
            final_val_acc = h['val_accuracy'][-1]
            gap = final_acc - final_val_acc
            if gap > 0.10:
                comment = ("Sobreajuste evidente. Recomendado: reducir epocas, "
                           "aumentar dropout o aplicar data augmentation.")
            elif final_val_acc < 0.70:
                comment = ("Bajo desempeno en validacion. Aumentar epocas "
                           "o activar fine-tuning.")
            else:
                comment = "Buen ajuste, la validacion se mantiene cercana al entrenamiento."

            analysis_block(
                f"Accuracy final - train: <b>{final_acc:.2%}</b>, "
                f"validacion: <b>{final_val_acc:.2%}</b>, "
                f"gap: <b>{gap:.2%}</b>.<br>{comment}"
            )


# ===========================================================================
# TAB 3 - Evaluacion
# ===========================================================================
with tab_eval:
    st.header("Evaluacion sobre el conjunto de test")

    if st.session_state.model is None:
        st.info("Entrenar un modelo primero en la pestana anterior.")
    elif st.session_state.X_test is None:
        st.warning("No hay conjunto de test cargado.")
    else:
        model = st.session_state.model
        X_te, y_te = st.session_state.X_test, st.session_state.y_test
        class_names = st.session_state.class_names

        if st.session_state.test_predictions is None:
            with st.spinner("Generando predicciones sobre el conjunto de test..."):
                probs = model.predict(X_te, batch_size=32, verbose=0)
                preds = np.argmax(probs, axis=1)
                st.session_state.test_predictions = preds
                st.session_state.test_probs = probs
        preds = st.session_state.test_predictions
        probs = st.session_state.test_probs

        acc = accuracy_score(y_te, preds)
        report = classification_report(y_te, preds, target_names=class_names,
                                       output_dict=True, zero_division=0)

        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{acc:.2%}")
        col2.metric("Precision (macro)", f"{report['macro avg']['precision']:.2%}")
        col3.metric("Recall (macro)", f"{report['macro avg']['recall']:.2%}")

        st.markdown("---")

        # --- VISUALIZACION 5: matriz de confusion --------------------------
        st.subheader("5. Matriz de confusion")
        fig5, cm = viz.plot_confusion_matrix(y_te, preds, class_names)
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.pyplot(fig5, use_container_width=True)
        with col_b:
            errors = int(cm.sum() - np.trace(cm))
            total  = int(cm.sum())
            cm_off = cm.copy(); np.fill_diagonal(cm_off, 0)
            worst_idx = np.unravel_index(cm_off.argmax(), cm_off.shape)
            worst_msg = (
                f"El error mas frecuente es confundir <b>{class_names[worst_idx[0]]}</b> "
                f"con <b>{class_names[worst_idx[1]]}</b> "
                f"({cm[worst_idx]} casos)."
            ) if cm_off.max() > 0 else "Sin errores de clasificacion en el test."
            analysis_block(
                f"Errores totales: <b>{errors}/{total}</b>.<br>{worst_msg}"
            )

            st.markdown("**Reporte detallado**")
            report_df = pd.DataFrame(report).T.round(3)
            st.dataframe(report_df, use_container_width=True)

        st.markdown("---")

        # --- VISUALIZACION 6: predicciones sobre muestras -------------------
        st.subheader("6. Inspeccion visual de predicciones")
        n_samples = st.slider("Cantidad de muestras", 4, 16, 8)
        test_df = st.session_state.splits['test']
        fig6 = viz.plot_predictions_grid(test_df, preds, probs, class_names, n=n_samples)
        st.pyplot(fig6, use_container_width=True)
        st.caption("Borde verde indica acierto, borde rojo indica error. "
                   "El porcentaje muestra la confianza del modelo.")


# ===========================================================================
# TAB 4 - Prediccion sobre imagenes nuevas
# ===========================================================================
with tab_predict:
    st.header("Prediccion sobre una imagen nueva")

    if st.session_state.model is None:
        st.info("Es necesario entrenar un modelo primero.")
    else:
        upload = st.file_uploader(
            "Subir una imagen (placa u objeto aleatorio)",
            type=['jpg', 'jpeg', 'png', 'bmp', 'webp']
        )
        if upload is not None:
            img = Image.open(upload).convert('RGB')

            col1, col2 = st.columns([1, 1])
            with col1:
                st.image(img, caption="Imagen cargada", use_container_width=True)

            with col2:
                pred_class, conf, probs = mu.predict_image(
                    st.session_state.model, img, st.session_state.class_names
                )
                color = viz.PALETTE.get(pred_class, '#888')
                st.markdown(
                    f"""
                    <div style="padding:18px; border-radius:10px;
                                background:{color}; color:#1A1A1A;
                                text-align:center; border: 2px solid #444;">
                        <h2 style='margin:0; color:#1A1A1A;'>{pred_class.upper()}</h2>
                        <p style='margin:6px 0 0 0; font-size:1.1em; color:#1A1A1A;'>
                            Confianza: <b>{conf:.1%}</b>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("**Probabilidades por clase**")
                prob_df = pd.DataFrame({
                    'clase': st.session_state.class_names,
                    'probabilidad': probs
                })
                st.bar_chart(prob_df.set_index('clase'))

            # ---------- SECCION OCR: lectura del texto de la placa ----------
            st.markdown("---")
            st.subheader("Lectura del texto de la placa")
            st.caption(
                "Esta funcion utiliza un modelo de OCR independiente del clasificador. "
                "El OCR detecta los caracteres y entrega un nivel de confianza para "
                "el bloque de texto reconocido."
            )

            if pred_class == "no_placa":
                st.info("La imagen fue clasificada como no_placa, se omite OCR.")
            elif not ocr.OCR_AVAILABLE:
                st.info(
                    "Para activar la lectura del texto de la placa, instalar EasyOCR:\n\n"
                    "```\npip install easyocr\n```\n\n"
                    "La primera ejecucion descarga aproximadamente 100 MB de modelos."
                )
            else:
                with st.spinner("Analizando texto en la imagen..."):
                    detections = ocr.read_plate_text(img)

                if not detections:
                    st.warning("No se detecto texto en la imagen.")
                else:
                    # Mejor candidato a placa
                    best = ocr.best_plate_candidate(detections)

                    col_a, col_b = st.columns([2, 1])
                    with col_a:
                        st.markdown("##### Resultado principal")
                        st.markdown(
                            f"<div style='font-family:monospace; font-size:2.2em; "
                            f"font-weight:bold; padding:14px 18px; "
                            f"background:#1A1A1A; color:#F5C518; "
                            f"text-align:center; border-radius:8px; "
                            f"letter-spacing:0.1em;'>"
                            f"{best['text_clean'] or best['text_raw']}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    with col_b:
                        st.metric("Confianza global", f"{best['confidence']:.1%}")
                        st.caption(f"Texto crudo OCR: `{best['text_raw']}`")

                    # Desglose caracter por caracter
                    st.markdown("##### Confianza por caracter")
                    chars = best['text_clean'] or best['text_raw']
                    if chars:
                        char_cols = st.columns(len(chars))
                        for i, ch in enumerate(chars):
                            # EasyOCR no proporciona confianza individual por
                            # caracter, por lo que se reporta la confianza del
                            # bloque para cada uno (aproximacion estandar).
                            char_cols[i].metric(
                                label=ch,
                                value=f"{best['confidence']:.0%}"
                            )
                        st.caption(
                            "Nota tecnica: EasyOCR entrega un unico valor de "
                            "confianza por bloque de texto detectado. Por eso "
                            "todos los caracteres del mismo bloque comparten el "
                            "mismo porcentaje. Para una confianza realmente "
                            "individual por caracter haria falta un OCR mas "
                            "granular (Tesseract con PSM 10) o un clasificador "
                            "de caracteres entrenado a medida."
                        )

                    # Todas las detecciones (si hay multiples lineas, p.ej. ciudad)
                    if len(detections) > 1:
                        st.markdown("##### Todas las detecciones")
                        det_df = pd.DataFrame([
                            {
                                'Texto detectado': d['text'],
                                'Texto limpio': ocr.clean_plate_format(d['text']),
                                'Confianza': f"{d['confidence']:.1%}",
                            }
                            for d in detections
                        ])
                        st.dataframe(det_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Las placas particulares colombianas son de fondo amarillo (norma RAD 14250) "
    "y las publicas de fondo blanco."
)
