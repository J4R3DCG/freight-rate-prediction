import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data")
pd.set_option("display.width", 200)

train = pd.read_csv(DATA / "train-test.csv", parse_dates=["date"])


def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


train["haversine"] = haversine(
    train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
)

cols = ["distance", "haversine", "weight", "market_index", "quote_signal",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
corr = train[cols].corr()


def seccion(t):
    print("\n" + "=" * 70)
    print(t)
    print("=" * 70)


seccion("1. MATRIZ COMPLETA (los numeros exactos de la figura 3)")
print(corr.round(4).to_string())


seccion("2. AFIRMACION: distance y haversine son duplicados")
v = corr.loc["distance", "haversine"]
print(f"Correlacion: {v:.8f}")
print(f"R cuadrada : {v**2:.8f}")
print(f"Una explica el {v**2:.2%} de la varianza de la otra")


seccion("3. AFIRMACION: weight, market_index y quote_signal son independientes")
indep = ["weight", "market_index", "quote_signal"]
sub = corr.loc[indep, cols].copy()
for c in indep:
    sub.loc[c, c] = np.nan

print(sub.round(4).to_string())
mx = sub.abs().max().max()
donde = sub.abs().stack().idxmax()
print(f"\nMaxima correlacion absoluta: {mx:.4f}  entre {donde[0]} y {donde[1]}")
print("Una correlacion maxima por debajo de 0.10 confirma independencia mutua.")


seccion("4. PRUEBA MAS FUERTE: peso contra tipo de equipo")
print("En datos reales de flete, un flatbed y un reefer cargan pesos distintos.")
print(train.groupby("equipment")["weight"].agg(["mean", "std", "count"]).round(1).to_string())
rango = train.groupby("equipment")["weight"].mean()
print(f"\nDiferencia entre el equipo mas pesado y el mas ligero: "
      f"{rango.max() - rango.min():,.1f} lb")
print(f"Como porcentaje del peso promedio: {(rango.max() - rango.min()) / train['weight'].mean():.2%}")


seccion("5. SEGUNDA PRUEBA: market_index contra el mes")
print("Un indice de mercado real deberia moverse con la temporada.")
print(train.groupby(train["date"].dt.month)["market_index"].mean().round(4).to_string())
por_mes = train.groupby(train["date"].dt.month)["market_index"].mean()
print(f"\nRango entre meses: {por_mes.max() - por_mes.min():.4f}")
print(f"Desviacion estandar global de market_index: {train['market_index'].std():.4f}")
print(f"Proporcion: {(por_mes.max() - por_mes.min()) / train['market_index'].std():.2%}")


seccion("6. LAS CORRELACIONES GEOGRAFICAS SI SON REALES")
print(f"pickup_lat   vs pickup_lon  : {corr.loc['pickup_lat','pickup_lon']:.4f}")
print(f"delivery_lat vs delivery_lon: {corr.loc['delivery_lat','delivery_lon']:.4f}")
print("Latitud alta con longitud alta: las ciudades del norte tienden al este.")
print()
print(f"distance vs pickup_lon  : {corr.loc['distance','pickup_lon']:.4f}")
print(f"distance vs delivery_lon: {corr.loc['distance','delivery_lon']:.4f}")
print("Longitud mas negativa es mas al oeste, y alla los recorridos son mas largos.")

norte = train[train["pickup_lat"] > train["pickup_lat"].median()]
sur = train[train["pickup_lat"] <= train["pickup_lat"].median()]
print(f"\nLongitud promedio de origenes al norte de la mediana: {norte['pickup_lon'].mean():.2f}")
print(f"Longitud promedio de origenes al sur de la mediana   : {sur['pickup_lon'].mean():.2f}")

oeste = train[train["pickup_lon"] < train["pickup_lon"].median()]
este = train[train["pickup_lon"] >= train["pickup_lon"].median()]
print(f"\nDistancia promedio desde origenes al oeste: {oeste['distance'].mean():,.1f} millas")
print(f"Distancia promedio desde origenes al este  : {este['distance'].mean():,.1f} millas")