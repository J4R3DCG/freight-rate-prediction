import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data")
pd.set_option("display.width", 160)

train = pd.read_csv(DATA / "train-test.csv", parse_dates=["date"])
val = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])

train["rate_per_mile"] = train["posted_rate"] / train["distance"]


def seccion(t):
    print("\n" + "=" * 70)
    print(t)
    print("=" * 70)


# A. market_index y quote_signal medidos contra rate_per_mile
seccion("A. SENAL DE market_index Y quote_signal")

cols = ["market_index", "quote_signal", "weight", "distance"]

print("Pearson (relacion lineal):")
print(train[cols + ["rate_per_mile"]].corr()["rate_per_mile"].drop("rate_per_mile").round(4).to_string())

print("\nSpearman (relacion monotona, no necesariamente lineal):")
print(train[cols + ["rate_per_mile"]].corr(method="spearman")["rate_per_mile"].drop("rate_per_mile").round(4).to_string())

# Promedio por decil: detecta relaciones en U o en escalon que las correlaciones no ven
for col in ["market_index", "quote_signal", "weight"]:
    sub = train[[col, "rate_per_mile"]].dropna()
    deciles = pd.qcut(sub[col], 10, labels=False, duplicates="drop")
    tabla = sub.groupby(deciles)["rate_per_mile"].agg(["mean", "count"])
    rango = tabla["mean"].max() - tabla["mean"].min()
    print(f"\nrate_per_mile promedio por decil de {col}:")
    print(tabla.round(3).to_string())
    print(f"  rango entre deciles: {rango:.3f}  (menor a 0.05 = ruido)")


# B. Diccionario ciudad -> coordenadas
seccion("B. CIUDAD -> COORDENADAS")

partes = []
for df in (train, val):
    partes.append(df[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    partes.append(df[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
ciudades = pd.concat(partes, ignore_index=True)

# Cada ciudad debe tener una sola coordenada
chk = ciudades.groupby("city").agg(lats=("lat", "nunique"), lons=("lon", "nunique"))
malas = chk[(chk["lats"] > 1) | (chk["lons"] > 1)]
print(f"Ciudades totales: {ciudades['city'].nunique()}")
print(f"Ciudades con coordenadas inconsistentes: {len(malas)}")
if len(malas):
    print(malas.to_string())

mapa = ciudades.groupby("city")[["lat", "lon"]].first()

for ciudad in ["Lexington", "Fort Wayne"]:
    if ciudad in mapa.index:
        print(f"OK  {ciudad}: {mapa.loc[ciudad, 'lat']:.4f}, {mapa.loc[ciudad, 'lon']:.4f}")
    else:
        print(f"FALTA  {ciudad} no aparece en los datos")

# La ruta fija de diciembre comparada con el resto del dataset
if {"Lexington", "Fort Wayne"} <= set(mapa.index):
    R = 3958.8
    la1, lo1 = np.radians(mapa.loc["Lexington"])
    la2, lo2 = np.radians(mapa.loc["Fort Wayne"])
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    hav = 2 * R * np.arcsin(np.sqrt(a))
    print(f"\nLinea recta Lexington-Fort Wayne: {hav:.1f} millas")
    print(f"Distancia que fija el scorer    : 360.0 millas")
    print(f"Ratio implicito                 : {360.0 / hav:.3f}   (mediana del dataset: 1.182)")

    n = ((train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")).sum()
    similares = train[train["distance"].between(300, 420) & train["equipment"].eq("Dry Van")]
    print(f"\nCargas Lexington->Fort Wayne en train: {n}")
    print(f"Cargas Dry Van de 300-420 millas     : {len(similares)}")
    print(f"  rate_per_mile promedio             : {similares['rate_per_mile'].mean():.3f}")


# C. Fuerza de la senal temporal
seccion("C. SENAL TEMPORAL")

train["dia"] = (train["date"] - train["date"].min()).dt.days

por_mes = train.groupby(train["date"].dt.month)["rate_per_mile"].agg(["mean", "std"])
print("rate_per_mile por mes:")
print(por_mes.round(3).to_string())

entre_meses = por_mes["mean"].std()
dentro_mes = por_mes["std"].mean()
print(f"\nVariacion ENTRE meses  : {entre_meses:.3f}")
print(f"Variacion DENTRO de mes: {dentro_mes:.3f}")
print(f"Proporcion: {entre_meses / dentro_mes:.1%}")
print("Si es menor al 20%, el tiempo es un factor secundario")

coef = np.polyfit(train["dia"], train["rate_per_mile"], 1)
print(f"\nTendencia lineal: {coef[0]:.6f} $/milla por dia")
print(f"Proyectada a 60 dias (fin de diciembre): {coef[0] * 60:+.3f} $/milla")

semanal = train.groupby(pd.Grouper(key="date", freq="W"))["rate_per_mile"].mean()
print(f"\nPromedio semanal - min {semanal.min():.3f}, max {semanal.max():.3f}")
print(f"Variacion pico a valle: {(semanal.max() / semanal.min() - 1):.1%}")