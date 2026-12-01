"""Entrenamiento del módulo de ML (FreshQuality AI).

Uso (desde la raíz del repo):  python src/ml/training.py

Flujo: carga -> validación del dataset -> split train/test -> comparación con CV
-> ajuste de hiperparámetros (solo en train) -> evaluación final en test
-> intervalos (regresión cuantílica) con verificación de cobertura
-> reentrenamiento con TODOS los datos -> guardado de modelo, metadatos y gráficos.
"""
import json
import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parents[2]
CSV = RAIZ / "data" / "tabular" / "dataset_mangos.csv"
DIR_MODELO = RAIZ / "src" / "ml"
DIR_REPORTES = RAIZ / "reports"
SEED = 42
NUM = ["temperatura_c", "humedad_relativa", "dias_almacenamiento"]
CAT = ["tipo_empaque"]
TARGET = "merma_porcentaje"
ALFA_BAJO, ALFA_ALTO = 0.10, 0.90          # intervalo del 80 %
UMBRALES_RIESGO = {"bajo_hasta": 20.0, "medio_hasta": 45.0}   # JUSTIFICAR en el informe


def cargar_datos() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    faltan = set(NUM + CAT + [TARGET]) - set(df.columns)
    assert not faltan, f"Faltan columnas en el CSV: {faltan}"
    assert df.isna().sum().sum() == 0, "El dataset tiene valores nulos"
    assert df[TARGET].between(0, 100).all(), "merma fuera de 0-100"
    assert len(df) >= 200, "El proyecto pide al menos 200 registros"
    return df


def pipeline(modelo) -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="error"), CAT)])
    return Pipeline([("preprocessor", pre), ("model", modelo)])


def comparar_modelos(X, y) -> pd.DataFrame:
    cv = KFold(5, shuffle=True, random_state=SEED)
    candidatos = {
        "Regresión lineal (baseline)": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
    }
    filas = []
    for nombre, m in candidatos.items():
        r = cross_validate(pipeline(m), X, y, cv=cv,
                           scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"])
        filas.append({"modelo": nombre,
                      "MAE": -r["test_neg_mean_absolute_error"].mean(),
                      "MAE_std": r["test_neg_mean_absolute_error"].std(),
                      "RMSE": -r["test_neg_root_mean_squared_error"].mean(),
                      "R2": r["test_r2"].mean()})
    return pd.DataFrame(filas).round(3)


def ajustar_gb(X, y) -> dict:
    grid = {"model__n_estimators": [100, 200, 300],
            "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.05, 0.1]}
    gs = GridSearchCV(pipeline(GradientBoostingRegressor(random_state=SEED)), grid,
                      cv=KFold(5, shuffle=True, random_state=SEED),
                      scoring="neg_mean_absolute_error", n_jobs=-1)
    gs.fit(X, y)
    return {k.replace("model__", ""): v for k, v in gs.best_params_.items()}


def entrenar_trio(X, y, params):
    """Modelo central + cuantiles inferior y superior."""
    central = pipeline(GradientBoostingRegressor(random_state=SEED, **params)).fit(X, y)
    bajo = pipeline(GradientBoostingRegressor(loss="quantile", alpha=ALFA_BAJO,
                                              random_state=SEED, **params)).fit(X, y)
    alto = pipeline(GradientBoostingRegressor(loss="quantile", alpha=ALFA_ALTO,
                                              random_state=SEED, **params)).fit(X, y)
    return central, bajo, alto


def main():
    DIR_REPORTES.mkdir(exist_ok=True)
    (DIR_REPORTES / "graficos").mkdir(exist_ok=True)
    df = cargar_datos()
    X, y = df[NUM + CAT], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

    print("== Comparación con validación cruzada (solo datos de entrenamiento) ==")
    tabla = comparar_modelos(X_tr, y_tr)
    print(tabla.to_string(index=False))

    print("\n== Ajuste de hiperparámetros de Gradient Boosting (CV en train) ==")
    params = ajustar_gb(X_tr, y_tr)
    print(params)

    print("\n== Evaluación final en el conjunto de prueba (no visto) ==")
    central, bajo, alto = entrenar_trio(X_tr, y_tr, params)
    pred = np.clip(central.predict(X_te), 0, 100)
    lo = np.minimum(np.clip(bajo.predict(X_te), 0, 100), pred)
    hi = np.maximum(np.clip(alto.predict(X_te), 0, 100), pred)
    metricas = {
        "MAE_test": round(mean_absolute_error(y_te, pred), 3),
        "RMSE_test": round(float(np.sqrt(mean_squared_error(y_te, pred))), 3),
        "R2_test": round(r2_score(y_te, pred), 3),
        "cobertura_intervalo_test": round(float(((y_te >= lo) & (y_te <= hi)).mean()), 3),
        "cobertura_nominal": ALFA_ALTO - ALFA_BAJO,
        "ancho_medio_intervalo": round(float((hi - lo).mean()), 2),
    }
    print(json.dumps(metricas, indent=2))

    # Gráficos para el informe
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].scatter(y_te, pred, alpha=.6); ax[0].plot([0, 100], [0, 100], "r--")
    ax[0].set(xlabel="Merma real (%)", ylabel="Merma predicha (%)", title="Predicción vs real (test)")
    ax[1].scatter(pred, y_te - pred, alpha=.6); ax[1].axhline(0, color="r", ls="--")
    ax[1].set(xlabel="Merma predicha (%)", ylabel="Residuo", title="Residuos (¿varianza creciente?)")
    imp = permutation_importance(central, X_te, y_te, n_repeats=20, random_state=SEED,
                                 scoring="neg_mean_absolute_error")
    orden = np.argsort(imp.importances_mean)
    ax[2].barh(np.array(X_te.columns)[orden], imp.importances_mean[orden])
    ax[2].set(xlabel="Aumento del MAE al permutar", title="Importancia de variables")
    plt.tight_layout(); plt.savefig(DIR_REPORTES / "graficos" / "evaluacion.png", dpi=150); plt.close()

    # Modelo de producción: reentrenado con TODOS los datos
    central, bajo, alto = entrenar_trio(X, y, params)
    joblib.dump({"central": central, "bajo": bajo, "alto": alto}, DIR_MODELO / "model.pkl")
    meta = {
        "fecha_entrenamiento": datetime.datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_registros": int(len(df)),
        "rangos": {c: [float(X[c].min()), float(X[c].max())] for c in NUM},
        "empaques": sorted(X["tipo_empaque"].unique().tolist()),
        "umbrales_riesgo": UMBRALES_RIESGO,
        "nivel_intervalo": ALFA_ALTO - ALFA_BAJO,
        "hiperparametros": params,
        "metricas_test": metricas,
    }
    (DIR_MODELO / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tabla.to_csv(DIR_REPORTES / "comparacion_modelos.csv", index=False)
    (DIR_REPORTES / "metricas.json").write_text(json.dumps(metricas, indent=2), encoding="utf-8")
    print("\nGuardado: model.pkl, model_meta.json, reports/")


if __name__ == "__main__":
    main()