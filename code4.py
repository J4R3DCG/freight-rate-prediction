import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("data")
OUT = Path("diagnostico")
OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 200)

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


def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def construir_features(df):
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
    X["trend"] = (f - ORIGEN).dt.days
    X["dow"] = f.dt.dayofweek
    X["month"] = f.dt.month
    X["day_of_year"] = f.dt.dayofyear
    X["is_weekend"] = (f.dt.dayofweek >= 5).astype(int)

    for eq in EQUIPOS:
        X[f"eq_{eq.replace(' ', '_')}"] = (df["equipment"] == eq).astype(int)

    for c in EXTRA:
        X[c] = df[c] if c in df.columns else np.nan

    return X


CORTE = pd.Timestamp("2025-09-01")
tr = train_raw[train_raw["date"] < CORTE].copy()
va = train_raw[train_raw["date"] >= CORTE].copy()

X_tr = construir_features(tr)
X_va = construir_features(va)

y_tr_rpm = (tr["posted_rate"] / tr["distance"]).values
y_tr_rpm = np.clip(y_tr_rpm, None, np.quantile(y_tr_rpm, 0.995))
y_va_usd = va["posted_rate"].values

modelo = HistGradientBoostingRegressor(
    max_iter=400, learning_rate=0.06, max_depth=6, random_state=42
).fit(X_tr, y_tr_rpm)

pred_va = modelo.predict(X_va) * va["distance"].values


print("=" * 70)
print("PARTE 1: CONCENTRACION DEL ERROR")
print("=" * 70)

err = np.abs(y_va_usd - pred_va)
sq = err ** 2
total_sq = sq.sum()
peores = np.sort(sq)[::-1]

print(f"Filas evaluadas: {len(err):,}")
print(f"MAE : {err.mean():.2f}")
print(f"RMSE: {np.sqrt(sq.mean()):.2f}\n")

print("Cuanto del error cuadratico total aportan las peores filas:")
for n in (1, 5, 10, 25, 50, 100, 500):
    print(f"  top {n:>4} filas ({n/len(err):>6.2%} del total): {peores[:n].sum()/total_sq:>6.1%}")

print("\nPercentiles del error absoluto en dolares:")
for p in (50, 75, 90, 95, 99, 99.9):
    print(f"  p{p:<5}: {np.percentile(err, p):>10,.2f}")
print(f"  maximo: {err.max():>10,.2f}")

print("\nRMSE recalculado quitando las peores filas:")
orden = np.argsort(sq)[::-1]
for n in (0, 5, 10, 25, 50, 100):
    keep = np.setdiff1d(np.arange(len(sq)), orden[:n])
    print(f"  sin las peores {n:>3}: RMSE = {np.sqrt(sq[keep].mean()):>8.2f}   MAE = {err[keep].mean():>7.2f}")


print("\n" + "=" * 70)
print("PARTE 2: RANGOS DE LAS FEATURES TEMPORALES")
print("=" * 70)

X_dec = construir_features(dec_raw)
for col in ("trend", "month", "day_of_year", "dow"):
    print(f"{col:<12} entrenamiento: {X_tr[col].min():>6.0f} a {X_tr[col].max():>6.0f}"
          f"   |  diciembre: {X_dec[col].min():>6.0f} a {X_dec[col].max():>6.0f}")
print("\nSi el rango de diciembre queda fuera del de entrenamiento, el arbol no extrapola:")
print("repite el valor aprendido en el limite mas cercano.")


print("\n" + "=" * 70)
print("PARTE 3: PREDICCIONES DE DICIEMBRE CON EL MODELO ACTUAL")
print("=" * 70)

pred_dec_rpm = modelo.predict(X_dec)
pred_dec_usd = pred_dec_rpm * dec_raw["distance"].values

tabla = pd.DataFrame({
    "fecha": dec_raw["date"].dt.strftime("%Y-%m-%d"),
    "dia": dec_raw["date"].dt.day_name().str[:3],
    "rpm": pred_dec_rpm.round(4),
    "usd": pred_dec_usd.round(2),
})
print(tabla.to_string(index=False))

rango = pred_dec_usd.max() - pred_dec_usd.min()
print(f"\nMinimo : ${pred_dec_usd.min():,.2f}")
print(f"Maximo : ${pred_dec_usd.max():,.2f}")
print(f"Rango  : ${rango:,.2f}")
print(f"Rango como % del promedio: {rango / pred_dec_usd.mean():.2%}")
print(f"Valores distintos entre los 31 dias: {len(np.unique(pred_dec_usd.round(2)))}")
print(f"\nAncla de cordura del EDA: ~$857")
print(f"Promedio predicho        : ${pred_dec_usd.mean():,.2f}")


print("\n" + "=" * 70)
print("PARTE 4: PREDICCIONES SOBRE TODO NOVIEMBRE-DICIEMBRE")
print("=" * 70)

X_val = construir_features(val_raw)
rpm_val = modelo.predict(X_val)
serie_val = pd.Series(rpm_val, index=val_raw["date"]).groupby(level=0).mean()
serie_tr = (train_raw["posted_rate"] / train_raw["distance"]).groupby(train_raw["date"]).mean()

print(f"Promedio diario predicho en nov-dic: min {serie_val.min():.4f}, max {serie_val.max():.4f}")
print(f"Promedio diario real en ene-oct    : min {serie_tr.min():.4f}, max {serie_tr.max():.4f}")


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8))

ax1.plot(dec_raw["date"], pred_dec_usd, marker="o", color="#064A56")
ax1.set_title("Prediccion de diciembre con el modelo actual")
ax1.set_ylabel("USD")
ax1.grid(alpha=0.3)

ax2.plot(serie_tr.index, serie_tr.rolling(7).mean(), label="real ene-oct (media movil 7d)", color="#888780")
ax2.plot(serie_val.index, serie_val.rolling(7).mean(), label="predicho nov-dic (media movil 7d)", color="#D85A30")
ax2.axvline(train_raw["date"].max(), color="#A32D2D", linestyle="--", linewidth=1)
ax2.set_title("Tarifa por milla: historico real contra prediccion futura")
ax2.set_ylabel("$ / milla")
ax2.legend()
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUT / "diagnostico.png", dpi=140)
print(f"\nGrafica guardada en: {OUT / 'diagnostico.png'}")