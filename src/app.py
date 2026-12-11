import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
import streamlit as st

st.set_page_config(page_title="Detector de Fraude - MLP", layout="wide")

st.title("Detector de Fraude con Tarjetas de Crédito")
st.caption(
    "Sistema basado en Red Neuronal Multicapa (MLP) entrenada con submuestreo balanceado (50/50)."
)

# Cargar modelo y escalador ya entrenados (no se reentrena nada aquí)
modelo = joblib.load("models/modelo_fraude.pkl")
scaler = joblib.load("models/scaler.pkl")

# --- BARRA LATERAL ---
st.sidebar.header("1. Regla de Decisión")
umbral = st.sidebar.slider(
    "Umbral de Alerta (Probabilidad mínima)",
    min_value=0.05,
    max_value=0.95,
    value=0.70,
    step=0.05,
    help="Si la red calcula una probabilidad mayor o igual a este valor, marca la compra como sospechosa.",
)
st.sidebar.caption(
    "• **Umbral bajo:** atrapa más fraudes, pero genera más falsas alarmas.\n"
    "• **Umbral alto:** molesta menos a clientes reales, pero puede dejar pasar fraudes."
)

st.sidebar.divider()
st.sidebar.header("2. Aprendizaje del Modelo")
st.sidebar.caption(
    "Evolución del error durante las 100 épocas de entrenamiento previo."
)
fig_loss, ax_loss = plt.subplots(figsize=(4, 2.4))
ax_loss.plot(modelo.loss_curve_, color="#1f77b4", linewidth=2)
ax_loss.set_xlabel("Época")
ax_loss.set_ylabel("Error (Loss)")
ax_loss.grid(alpha=0.3)
st.sidebar.pyplot(fig_loss)

# --- PANEL PRINCIPAL ---
archivo = st.file_uploader(
    "Cargá el archivo CSV de transacciones a evaluar",
    type=["csv"],
    help="El archivo debe incluir las columnas Time, V1..V28 y Amount.",
)

if archivo is not None:
    try:
        df = pd.read_csv(archivo)
        columnas = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

        if not all(c in df.columns for c in columnas):
            st.error(
                "Archivo inválido: faltan columnas requeridas (Time, V1..V28, Amount)."
            )
            st.stop()

        if df[columnas].isnull().any().any():
            st.error(
                "Archivo inválido: existen celdas vacías o con valores nulos."
            )
            st.stop()

        # Aplicar exactamente el mismo escalado que en entrenamiento
        X = df[columnas].copy()
        X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])

        # Propagación hacia adelante -> Probabilidad de la neurona Sigmoide
        probs = modelo.predict_proba(X)[:, 1]
        df["Prob_Fraude"] = probs
        preds = (probs >= umbral).astype(int)
        df["Alerta"] = preds

        # Banner de impacto operativo
        total_tx = len(df)
        total_alertas = int(preds.sum())
        alertas_cada_mil = (total_alertas / total_tx) * 1000

        st.info(
            f"**Impacto operativo (Umbral {umbral:.2f}):** De **{total_tx:,}** transacciones analizadas, "
            f"se dispararon **{total_alertas:,} alertas** (**{alertas_cada_mil:.1f} alertas por cada 1.000 compras**)."
        )

        # Sección de Auditoría (cuando el CSV trae la columna real 'Class')
        if "Class" in df.columns:
            y_real = df["Class"]
            cm = confusion_matrix(y_real, preds)
            prec = precision_score(y_real, preds, zero_division=0)
            sens = recall_score(y_real, preds, zero_division=0)
            acc = accuracy_score(y_real, preds)
            acc_base = accuracy_score(y_real, np.zeros_like(y_real))

            st.subheader("Rendimiento del Modelo")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Sensibilidad (Fraudes atrapados)",
                f"{sens*100:.1f}%",
                help="Porcentaje de fraudes reales que la red logró detectar.",
            )
            c2.metric(
                "Precisión (Alertas certeras)",
                f"{prec*100:.1f}%",
                help="De todas las alertas disparadas, qué porcentaje eran fraudes reales.",
            )
            c3.metric(
                "Exactitud de la Red",
                f"{acc*100:.2f}%",
                help="Porcentaje total de aciertos (normales + fraudes).",
            )
            c4.metric(
                "Exactitud Modelo Base (todo 0)",
                f"{acc_base*100:.2f}%",
                delta="0% fraudes atrapados",
                delta_color="off",
                help="Demuestra por qué la exactitud engaña: decir siempre 'Normal' acierta 99.83% pero no sirve.",
            )

            st.divider()
            col_izq, col_der = st.columns(2)

            # Gráfico 1: Matriz de Confusión con etiquetas descriptivas
            with col_izq:
                st.subheader("Matriz de Confusión")
                st.caption(
                    "Cruza la realidad del banco (filas) contra la decisión de la red (columnas)."
                )
                fig_cm, ax_cm = plt.subplots(figsize=(5.4, 3.6))
                cm_visual = np.log1p(cm)
                vmax = cm_visual.max() if cm_visual.max() > 0 else 1.0
                ax_cm.imshow(cm_visual, cmap="Blues", aspect="auto", vmin=0, vmax=vmax)
                ax_cm.set_xticks([0, 1])
                ax_cm.set_yticks([0, 1])
                ax_cm.set_xticklabels(["Red: Normal", "Red: Alerta Fraude"], fontsize=9.5)
                ax_cm.set_yticklabels(["Real: Normal", "Real: Fraude"], fontsize=9.5)
                ax_cm.tick_params(length=0, pad=8)
                ax_cm.axhline(0.5, color="#cbd5e1", linewidth=1.5)
                ax_cm.axvline(0.5, color="#cbd5e1", linewidth=1.5)
                for spine in ax_cm.spines.values():
                    spine.set_edgecolor("#cbd5e1")

                etiquetas_celdas = [
                    ["Verdadero Negativo\n(Aprobada OK)", "Falso Positivo\n(Falsa Alarma)"],
                    ["Falso Negativo\n(Fraude Escapado)", "Verdadero Positivo\n(Fraude Atrapado)"],
                ]
                for i in range(2):
                    for j in range(2):
                        es_oscuro = (cm_visual[i, j] / vmax) > 0.55
                        color_num = "white" if es_oscuro else "#1f2937"
                        color_lbl = "white" if es_oscuro else "#374151"
                        ax_cm.text(
                            j,
                            i - 0.14,
                            f"{cm[i, j]:,}",
                            ha="center",
                            va="center",
                            color=color_num,
                            fontsize=14,
                            fontweight="bold",
                        )
                        ax_cm.text(
                            j,
                            i + 0.18,
                            etiquetas_celdas[i][j],
                            ha="center",
                            va="center",
                            color=color_lbl,
                            fontsize=8.5,
                            linespacing=1.25,
                        )
                fig_cm.tight_layout()
                st.pyplot(fig_cm)

            # Gráfico 2: Distribución de Probabilidades + Corte de Umbral
            with col_der:
                st.subheader("Distribución de Probabilidades y Umbral")
                st.caption(
                    "Todo lo que queda a la derecha de la línea roja dispara una alerta de fraude."
                )
                fig_hist, ax_hist = plt.subplots(figsize=(4.5, 3.2))
                ax_hist.hist(
                    probs, bins=30, color="#6baed6", edgecolor="black", log=True
                )
                ax_hist.axvline(
                    umbral,
                    color="#d62728",
                    linestyle="--",
                    linewidth=2.2,
                    label=f"Umbral actual ({umbral:.2f})",
                )
                ax_hist.set_xlabel("Probabilidad calculada por la red (Sigmoide)")
                ax_hist.set_ylabel("Cantidad de compras (escala log)")
                ax_hist.legend()
                ax_hist.grid(alpha=0.25)
                st.pyplot(fig_hist)

        # Tabla enriquecida con colores y etiquetas legibles
        st.divider()
        st.subheader(f"Detalle de Transacciones Sospechosas ({total_alertas:,} alertas)")
        st.caption(
            "Ordenadas de mayor a menor probabilidad de fraude según la red neuronal."
        )

        sospechosas = df[df["Alerta"] == 1].sort_values(
            by="Prob_Fraude", ascending=False
        ).copy()

        # Formatear probabilidad en porcentaje legible
        sospechosas["Riesgo_Detectado"] = (sospechosas["Prob_Fraude"] * 100).map(
            "{:.2f}%".format
        )
        sospechosas["Monto_USD"] = sospechosas["Amount"].map("${:,.2f}".format)

        if "Class" in sospechosas.columns:
            sospechosas["Resultado_Real"] = np.where(
                sospechosas["Class"] == 1,
                "Fraude Real (Atrapado)",
                "Compra Normal (Falsa Alarma)",
            )
            cols_ver = ["Time", "Monto_USD", "Riesgo_Detectado", "Resultado_Real"]

            def colorear_fila(fila):
                if "Fraude Real" in fila["Resultado_Real"]:
                    return ["background-color: rgba(46, 204, 113, 0.22)"] * len(fila)
                return ["background-color: rgba(231, 76, 60, 0.16)"] * len(fila)

            st.dataframe(
                sospechosas[cols_ver].style.apply(colorear_fila, axis=1),
                use_container_width=True,
            )
        else:
            cols_ver = ["Time", "Monto_USD", "Riesgo_Detectado"]
            st.dataframe(sospechosas[cols_ver], use_container_width=True)

    except Exception as e:
        st.error(f"Error al procesar el archivo: {e}")