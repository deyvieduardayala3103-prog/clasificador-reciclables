"""HT-02 · Regresión lineal simple: cantidad de hojas vs. peso en gramos.

Antes de ejecutar, llena datos_regresion/hojas_peso.csv con TUS
mediciones (una fila por pesada, por ejemplo 1, 5, 10, 15 ... 100 hojas).
Columnas: hojas,peso_g

Uso:  python regresion_lineal.py
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from config import DIR_REGRESION, DIR_RESULTADOS, SEMILLA

RUTA_CSV = DIR_REGRESION / "hojas_peso.csv"
MINIMO_FILAS = 10


def main():
    DIR_RESULTADOS.mkdir(exist_ok=True)
    if not RUTA_CSV.exists():
        sys.exit(f"No se encontró {RUTA_CSV}. Crea el archivo con las columnas hojas,peso_g")

    datos = pd.read_csv(RUTA_CSV).dropna()
    if len(datos) < MINIMO_FILAS:
        sys.exit(f"{RUTA_CSV.name} tiene {len(datos)} filas. Registra al menos "
                 f"{MINIMO_FILAS} mediciones (se recomiendan 15 a 20).")

    print("Datos registrados:")
    print(datos.describe().round(2).to_string())
    print(f"Correlación de Pearson: {datos.hojas.corr(datos.peso_g):.4f}")

    X = datos[["hojas"]].to_numpy()
    y = datos["peso_g"].to_numpy()
    X_ent, X_pru, y_ent, y_pru = train_test_split(
        X, y, test_size=0.3, random_state=SEMILLA)

    modelo = LinearRegression().fit(X_ent, y_ent)
    y_pred = modelo.predict(X_pru)

    mse = mean_squared_error(y_pru, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_pru, y_pred)
    pendiente, intercepto = modelo.coef_[0], modelo.intercept_

    resumen = (
        f"Ecuación: peso_g = {pendiente:.4f} * hojas + {intercepto:.4f}\n"
        f"Peso estimado por hoja: {pendiente:.3f} g\n"
        f"Entrenamiento: {len(X_ent)} puntos · Prueba: {len(X_pru)} puntos\n"
        f"MSE (prueba):  {mse:.4f} g²\n"
        f"RMSE (prueba): {rmse:.4f} g\n"
        f"R² (prueba):   {r2:.4f}\n"
    )
    print("\n" + resumen)
    (DIR_RESULTADOS / "metricas_regresion.txt").write_text(resumen, encoding="utf-8")

    pd.DataFrame({"hojas": X_pru.ravel(), "peso_real_g": y_pru,
                  "peso_predicho_g": y_pred.round(3),
                  "error_g": (y_pru - y_pred).round(3)}
                 ).sort_values("hojas").to_csv(
        DIR_RESULTADOS / "predicciones_regresion.csv", index=False)

    x_linea = np.linspace(0, X.max() * 1.05, 100).reshape(-1, 1)
    plt.figure(figsize=(7, 4.5))
    plt.scatter(X_ent, y_ent, color="#1f5fa8", label="Entrenamiento")
    plt.scatter(X_pru, y_pru, color="#f2b705", edgecolor="black",
                s=60, label="Prueba")
    plt.plot(x_linea, modelo.predict(x_linea), color="#c0392b",
             label=f"y = {pendiente:.3f}x + {intercepto:.2f}")
    plt.title(f"Regresión lineal: hojas vs. peso  (R² = {r2:.3f}, RMSE = {rmse:.2f} g)")
    plt.xlabel("Cantidad de hojas")
    plt.ylabel("Peso (g)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(DIR_RESULTADOS / "regresion_lineal.png", dpi=150)
    plt.close()
    print("Gráfico guardado en resultados/regresion_lineal.png")


if __name__ == "__main__":
    main()
