from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
COLUMNAS_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def entrenar(
    ruta_csv: Path = BASE_DIR / "data" / "creditcard.csv",
    dir_modelos: Path = BASE_DIR / "models",
    ruta_muestra: Path = BASE_DIR / "data" / "muestra_prueba.csv",
) -> None:
    """Entrena el MLP para detección de fraude y guarda modelo, scaler y muestra de prueba."""
    if not ruta_csv.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset en '{ruta_csv}'.\n"
            "Descargá 'creditcard.csv' desde Kaggle (mlg-ulb/creditcardfraud) "
            "y colocalo en la carpeta 'data/creditcard.csv' antes de ejecutar este script."
        )

    dir_modelos.mkdir(parents=True, exist_ok=True)
    ruta_muestra.parent.mkdir(parents=True, exist_ok=True)


    # 1. Cargar dataset (284.807 filas, 31 columnas)
    df = pd.read_csv(ruta_csv)

    columnas_requeridas = COLUMNAS_FEATURES + ["Class"]
    faltantes = [c for c in columnas_requeridas if c not in df.columns]
    if faltantes:
        raise ValueError(
            f"El CSV no contiene las columnas requeridas: {', '.join(faltantes)}"
        )


    # 2. Separar 80% Estudio y 20% Examen Real (mantiene el 0.17% de fraudes en ambos)
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["Class"]
    )
    train_df = train_df.copy()


    # Guardamos el 20% crudo para probarlo en la interfaz
    test_df.to_csv(ruta_muestra, index=False)


    # 3. Normalizar Time y Amount (aprendiendo escala SOLO del 80% de entrenamiento)
    scaler = StandardScaler()
    train_df[["Time", "Amount"]] = scaler.fit_transform(train_df[["Time", "Amount"]])


    # 4. Técnica de desbalance: Submuestreo (Undersampling) 50% fraudes / 50% normales
    fraudes = train_df[train_df["Class"] == 1]
    normales = train_df[train_df["Class"] == 0].sample(
        n=len(fraudes), random_state=42
    )
    train_balanceado = pd.concat([fraudes, normales]).sample(
        frac=1, random_state=42
    )  # Mezclar al azar

    X_train = train_balanceado[COLUMNAS_FEATURES]
    y_train = train_balanceado["Class"]


    # 5. Red Multicapa (30 entradas -> 32 ocultas ReLU -> 16 ocultas ReLU -> Salida Sigmoide)
    modelo = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        max_iter=100,
        random_state=42,
    )
    modelo.fit(X_train, y_train)


    # 6. Guardar el conocimiento entrenado (pesos, sesgos y curva de pérdida)
    ruta_modelo = dir_modelos / "modelo_fraude.pkl"
    ruta_scaler = dir_modelos / "scaler.pkl"
    joblib.dump(modelo, ruta_modelo)
    joblib.dump(scaler, ruta_scaler)

    print(
        f"Entrenamiento finalizado.\n"
        f"- Filas totales: {len(df)} | Entrenamiento balanceado: {len(train_balanceado)} "
        f"({len(fraudes)} fraudes / {len(normales)} normales)\n"
        f"- Muestra de prueba (20%): {len(test_df)} filas -> {ruta_muestra}\n"
        f"- Modelo guardado en: {ruta_modelo}\n"
        f"- Escalador guardado en: {ruta_scaler}"
    )


if __name__ == "__main__":
    try:
        entrenar()
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
