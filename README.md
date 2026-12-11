# Detección de Fraude con Tarjetas de Crédito (MLP)

**Trabajo Final Integrador — Inteligencia Artificial**

Sistema de detección de fraude en transacciones con tarjetas de crédito utilizando un Perceptrón Multicapa (`MLPClassifier`) e interfaz interactiva en Streamlit.

---

## 1. Estructura del Proyecto

```text
detector-fraude-mlp/
├── data/
│   ├── creditcard.csv          # Dataset original de Kaggle
│   └── muestra_prueba.csv      # 20% de datos nunca vistos (generado por entrenar.py)
├── models/
│   ├── modelo_fraude.pkl       # Pesos (W) y sesgos (b) entrenados
│   └── scaler.pkl              # Escalador guardado para normalizar Time y Amount
├── src/
│   ├── entrenar.py             # Script de entrenamiento
│   └── app.py                  # Interfaz gráfica en Streamlit
├── .gitignore                  # Ignora data/creditcard.csv y venv/
├── requirements.txt            # Librerías necesarias
└── README.md                   # Explicación del proyecto
```

---

## 2. Requisitos Previos

1. **Python 3.10+** instalado.
2. Descargar el dataset **Credit Card Fraud Detection** desde Kaggle y guardar el archivo `creditcard.csv` dentro de la carpeta `data/` (`data/creditcard.csv`).

---

## 3. Instalación y Ejecución

### Paso 1: Crear y activar el entorno virtual

En **Windows (PowerShell)**:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

En **Linux / Mac**:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Paso 2: Entrenar el modelo (una sola vez)

Con `data/creditcard.csv` en su lugar:

```bash
python src/entrenar.py
```

Esto genera:
- `models/modelo_fraude.pkl` (red neuronal entrenada)
- `models/scaler.pkl` (escalador `StandardScaler` ajustado solo sobre el 80% de entrenamiento)
- `data/muestra_prueba.csv` (20% estratificado sin escalar, listo para evaluar en la interfaz)

### Paso 3: Iniciar la aplicación web

```bash
streamlit run src/app.py
```

Luego subí `data/muestra_prueba.csv` en la interfaz y ajustá el deslizador de **Umbral de Alerta** en la barra lateral.

---

## 4. Arquitectura y Pipeline

1. **División estratificada 80/20:** Se separa el 20% (`muestra_prueba.csv`) *antes* de cualquier transformación o balanceo para preservar el desbalance real (~0,17% de fraudes).
2. **Normalización (`StandardScaler`):** Se ajusta únicamente con el 80% de entrenamiento sobre `Time` y `Amount` (las componentes `V1`..`V28` ya provienen de PCA).
3. **Submuestreo (Undersampling) 50/50:** En entrenamiento se toman todos los fraudes y una muestra aleatoria del mismo tamaño de transacciones normales, mezclando el conjunto resultante.
4. **Red Neuronal Multicapa (`MLPClassifier`):**
   - 30 entradas (`Time`, `V1`..`V28`, `Amount`)
   - Capa oculta 1: 32 neuronas (`ReLU`)
   - Capa oculta 2: 16 neuronas (`ReLU`)
   - Salida: probabilidad sigmoide entre `0` y `1` (`max_iter=100`, `random_state=42`)

---

## 5. Visualizaciones y Métricas en la App

1. **Curva de Pérdida (`modelo.loss_curve_`):** Muestra la evolución del error (*Log-Loss*) por época durante el entrenamiento.
2. **Matriz de Confusión:** Cruza predicciones contra etiquetas reales (Verdaderos Negativos, Falsos Positivos, Falsos Negativos, Verdaderos Positivos).
3. **Histograma de Probabilidades (escala logarítmica) + Línea de Umbral:** Permite observar cómo el umbral elegido (`0.05` a `0.95`) separa transacciones normales de alertas.
4. **La Trampa de la Exactitud:** Compara la exactitud de la red contra un modelo trivial que predice siempre `0` (~99,83% de exactitud pero 0% de fraudes detectados).
