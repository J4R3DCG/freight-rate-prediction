"""
Paso 1: Exploracion de datos - Freight Rate Challenge

Colocar este archivo en la raiz del proyecto (junto a score.py) y correr:
    python 01_eda.py

Genera: eda_output/rate_over_time.png
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

DATA = Path("data")
OUT = Path("eda_output")
OUT.mkdir(exist_ok=True)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)


def seccion(titulo):
    print("\n" + "=" * 70)
    print(titulo)
    print("=" * 70)


# ---------------------------------------------------------------
# Carga
# ---------------------------------------------------------------
train = pd.read_csv(DATA / "train-test.csv", parse_dates=["date"])
val = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
dec = pd.read_csv(DATA / "december-chart-inputs.csv", parse_dates=["date"])

seccion("1. TAMANOS Y COLUMNAS")
print(f"train_test : {train.shape[0]:>7,} filas x {train.shape[1]} columnas")
print(f"validation : {val.shape[0]:>7,} filas x {val.shape[1]} columnas")
print(f"december   : {dec.shape[0]:>7,} filas x {dec.shape[1]} columnas")
print("\nColumnas en train pero NO en validation:", sorted(set(train.columns) - set(val.columns)))
print("Columnas en validation pero NO en train:", sorted(set(val.columns) - set(train.columns)))
print("Columnas en train pero NO en december  :", sorted(set(train.columns) - set(dec.columns)))

# ---------------------------------------------------------------
# 2. RANGOS DE FECHA  <-- esto decide el tipo de split
# ---------------------------------------------------------------
seccion("2. RANGOS DE FECHA")
for nombre, df in [("train_test", train), ("validation", val), ("december", dec)]:
    print(f"{nombre:<11}: {df['date'].min().date()}  ->  {df['date'].max().date()}")

print("\nFilas de train por mes:")
print(train["date"].dt.to_period("M").value_counts().sort_index().to_string())

# ---------------------------------------------------------------
# 3. Calidad de datos
# ---------------------------------------------------------------
seccion("3. NULOS Y DUPLICADOS")
nulos = train.isna().sum()
print("Nulos en train:")
print(nulos[nulos > 0].to_string() if nulos.sum() else "  (ninguno)")

nulos_val = val.isna().sum()
print("\nNulos en validation:")
print(nulos_val[nulos_val > 0].to_string() if nulos_val.sum() else "  (ninguno)")

print(f"\nload_id duplicados en train      : {train['load_id'].duplicated().sum()}")
print(f"Filas completamente duplicadas   : {train.duplicated().sum()}")
sin_id = [c for c in train.columns if c != "load_id"]
print(f"Duplicados ignorando load_id     : {train.duplicated(subset=sin_id).sum()}")

# ---------------------------------------------------------------
# 4. Variable objetivo
# ---------------------------------------------------------------
seccion("4. VARIABLE OBJETIVO (posted_rate)")
print(train["posted_rate"].describe().to_string())
print(f"\nValores <= 0 : {(train['posted_rate'] <= 0).sum()}")
print(f"Nulos        : {train['posted_rate'].isna().sum()}")

# Tarifa por milla: la unidad natural del negocio
valido = train["distance"] > 0
train.loc[valido, "rate_per_mile"] = train.loc[valido, "posted_rate"] / train.loc[valido, "distance"]
print("\nTarifa por milla:")
print(train["rate_per_mile"].describe().to_string())
print("\nPercentiles extremos de rate_per_mile:")
print(train["rate_per_mile"].quantile([0.001, 0.01, 0.5, 0.99, 0.999]).to_string())

# ---------------------------------------------------------------
# 5. Distancia declarada vs distancia real (haversine)
# ---------------------------------------------------------------
seccion("5. DISTANCIA DECLARADA VS HAVERSINE")


def haversine_millas(lat1, lon1, lat2, lon2):
    """Distancia en linea recta sobre la superficie terrestre, en millas."""
    R = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


train["haversine"] = haversine_millas(
    train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
)
# Ratio esperado: carretera es ~1.15-1.35x la linea recta. Menos de 1.0 es imposible.
train["ratio"] = train["distance"] / train["haversine"].replace(0, np.nan)

print(train["ratio"].describe().to_string())
imposibles = (train["ratio"] < 1.0).sum()
sospechosas = (train["ratio"] > 2.0).sum()
print(f"\nFilas con distance < linea recta (IMPOSIBLE) : {imposibles}  ({imposibles/len(train):.2%})")
print(f"Filas con ratio > 2.0 (sospechoso)           : {sospechosas}  ({sospechosas/len(train):.2%})")

if imposibles:
    print("\nEjemplos de filas imposibles:")
    print(
        train.loc[train["ratio"] < 1.0, ["pickup", "delivery", "distance", "haversine", "ratio"]]
        .head(8)
        .to_string(index=False)
    )

# ---------------------------------------------------------------
# 6. Categoricas
# ---------------------------------------------------------------
seccion("6. CATEGORICAS")
print(f"Ciudades unicas de origen  : {train['pickup'].nunique()}")
print(f"Ciudades unicas de destino : {train['delivery'].nunique()}")
print(f"Rutas unicas (origen->destino): {(train['pickup'] + '->' + train['delivery']).nunique()}")
print("\nEquipos y su frecuencia:")
print(train["equipment"].value_counts().to_string())

# Categorias en validation que no existen en train
for col in ["pickup", "delivery", "equipment"]:
    nuevas = set(val[col].unique()) - set(train[col].unique())
    print(f"\nValores de '{col}' en validation que NO estan en train: {len(nuevas)}")
    if nuevas:
        print("  ", sorted(nuevas)[:10])

# ---------------------------------------------------------------
# 7. Correlaciones  <-- aqui se detecta posible leakage
# ---------------------------------------------------------------
seccion("7. CORRELACIONES CON posted_rate")
numericas = ["distance", "weight", "market_index", "quote_signal", "haversine"]
corr = train[numericas + ["posted_rate"]].corr()["posted_rate"].drop("posted_rate")
print(corr.sort_values(ascending=False).to_string())
print("\n>>> OJO: una correlacion cercana a 0.95+ es senal de fuga de informacion (leakage).")

# ---------------------------------------------------------------
# 8. Comportamiento en el tiempo  <-- justifica la grafica de diciembre
# ---------------------------------------------------------------
seccion("8. TARIFA EN EL TIEMPO")
mensual = train.set_index("date")["rate_per_mile"].resample("ME").mean()
print("Promedio mensual de tarifa por milla:")
print(mensual.round(3).to_string())

print("\nPromedio de rate_per_mile por dia de la semana (0=lunes):")
print(train.groupby(train["date"].dt.dayofweek)["rate_per_mile"].mean().round(3).to_string())

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(mensual.index, mensual.values, marker="o")
ax.set_title("Tarifa promedio por milla, por mes")
ax.set_ylabel("$ / milla")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "rate_over_time.png", dpi=140)
print(f"\nGrafica guardada en: {OUT / 'rate_over_time.png'}")

seccion("LISTO - revisa la grafica y pega la salida completa")