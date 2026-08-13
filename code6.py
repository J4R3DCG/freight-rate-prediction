import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA = Path("data")

train_raw = pd.read_csv(DATA / "train-test.csv", parse_dates=["date"])
val_raw = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
dec_raw = pd.read_csv(DATA / "december-chart-inputs.csv", parse_dates=["date"])

partes = []
for df in (train_raw, val_raw):
    partes.append(df[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    partes.append(df[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
CITY = pd.concat(partes, ignore_index=True).groupby("city")[["lat", "lon"]].first()

ORIGEN = train_raw["date"].min()
EQUIPOS = ["Dry Van", "Reefer", "Flatbed"]
EXTRA = ["market_index", "quote_signal"]
GBM = dict(max_iter=400, learning_rate=0.06, max_depth=6, random_state=42)


def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def construir(df, tiempo_completo=True):
    X = pd.DataFrame(index=df.index)
    if "pickup_lat" in df.columns:
        plat, plon = df["pickup_lat"], df["pickup_lon"]
        dlat, dlon = df["delivery_lat"], df["delivery_lon"]
    else:
        plat = df["pickup"].map(CITY["lat"])
        plon = df["pickup"].map(CITY["lon"])
        dlat = df["delivery"].map(CITY["lat"])
        dlon = df["delivery"].map(CITY["lon"])

    X["pickup_lat"], X["pickup_lon"] = plat, plon
    X["delivery_lat"], X["delivery_lon"] = dlat, dlon
    X["delta_lat"], X["delta_lon"] = dlat - plat, dlon - plon

    hav = haversine(plat, plon, dlat, dlon)
    X["haversine"] = hav
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["ratio"] = df["distance"] / hav
    X["weight"] = df["weight"]

    f = df["date"]
    X["dow"] = f.dt.dayofweek
    X["is_weekend"] = (f.dt.dayofweek >= 5).astype(int)
    if tiempo_completo:
        X["trend"] = (f - ORIGEN).dt.days
        X["month"] = f.dt.month
        X["day_of_year"] = f.dt.dayofyear

    for eq in EQUIPOS:
        X[f"eq_{eq.replace(' ', '_')}"] = (df["equipment"] == eq).astype(int)
    for c in EXTRA:
        X[c] = df[c] if c in df.columns else np.nan
    return X


def metricas(y, p):
    return (mean_absolute_error(y, p), np.sqrt(mean_squared_error(y, p)),
            np.mean(np.abs((y - p) / y)) * 100)


# Seleccion sobre el split temporal
CORTE = pd.Timestamp("2025-09-01")
tr = train_raw[train_raw["date"] < CORTE]
va = train_raw[train_raw["date"] >= CORTE]

y_tr = np.clip(*[(tr["posted_rate"] / tr["distance"]).values][:1],
               None, np.quantile((tr["posted_rate"] / tr["distance"]).values, 0.995))
y_va_usd = va["posted_rate"].values
d_va = va["distance"].values

print("=" * 74)
print("SELECCION: TIEMPO COMPLETO CONTRA SOLO DIA DE SEMANA")
print("=" * 74)

puntajes = {}
for completo in (True, False):
    m = HistGradientBoostingRegressor(**GBM).fit(construir(tr, completo), y_tr)
    mae, rmse, mape = metricas(y_va_usd, m.predict(construir(va, completo)) * d_va)
    etiqueta = "trend+month+doy+dow" if completo else "solo dow"
    puntajes[completo] = mae
    print(f"{etiqueta:<24} MAE {mae:8.2f}   RMSE {rmse:8.2f}   MAPE {mape:6.2f}%")

COMPLETO = puntajes[True] <= puntajes[False]
print(f"\nDiferencia: {puntajes[False] - puntajes[True]:+.2f} dolares")
print(f"Elegido: {'tiempo completo' if COMPLETO else 'solo dia de semana'}")


# Reentrenamiento con enero-octubre completo
print("\n" + "=" * 74)
print("MODELO FINAL: REENTRENADO CON ENERO-OCTUBRE")
print("=" * 74)

y_full = (train_raw["posted_rate"] / train_raw["distance"]).values
TOPE = np.quantile(y_full, 0.995)
y_full = np.clip(y_full, None, TOPE)

final = HistGradientBoostingRegressor(**GBM).fit(construir(train_raw, COMPLETO), y_full)
print(f"Filas de entrenamiento: {len(train_raw):,}")
print(f"Tope de recorte p99.5 : {TOPE:.4f} $/milla")


# Entregable 1: los 12,000
pred_val = final.predict(construir(val_raw, COMPLETO)) * val_raw["distance"].values
pred_val = np.maximum(pred_val, 1.0)

salida = pd.DataFrame({"load_id": val_raw["load_id"], "predicted_rate": pred_val.round(2)})
plantilla = pd.read_csv(DATA / "validation-predictions-template.csv")
salida = plantilla[["load_id"]].merge(salida, on="load_id", how="left")

assert len(salida) == 12000, "deben ser 12,000 filas"
assert salida["predicted_rate"].notna().all(), "hay predicciones faltantes"
assert (salida["predicted_rate"] > 0).all(), "hay valores no positivos"
salida.to_csv("validation_predictions.csv", index=False)

print(f"\nvalidation_predictions.csv escrito")
print(f"  min ${salida['predicted_rate'].min():,.2f}   "
      f"mediana ${salida['predicted_rate'].median():,.2f}   "
      f"max ${salida['predicted_rate'].max():,.2f}")


# Entregable 2: diciembre, conservando las 7 columnas originales
dec_out = dec_raw.copy()
pred_dec = final.predict(construir(dec_raw, COMPLETO)) * dec_raw["distance"].values
dec_out["predicted_rate"] = np.maximum(pred_dec, 1.0).round(2)
dec_out["date"] = dec_raw["date"].dt.strftime("%Y-%m-%d")

cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
assert list(dec_out.columns) == cols, f"orden de columnas incorrecto: {list(dec_out.columns)}"
dec_out.to_csv(DATA / "december_chart_inputs.csv", index=False)

r = dec_out["predicted_rate"]
print(f"\ndecember_chart_inputs.csv actualizado")
print(f"  min ${r.min():,.2f}   max ${r.max():,.2f}   rango ${r.max()-r.min():,.2f} "
      f"({(r.max()-r.min())/r.mean():.2%})")
print(f"  promedio ${r.mean():,.2f}   valores distintos: {r.nunique()}")
print(f"  ancla del EDA: ~$857")

print("\nSiguiente paso:")
print("  python score.py --predictions validation_predictions.csv "
      "--december-predictions data/december_chart_inputs.csv")