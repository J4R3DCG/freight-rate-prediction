import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA = Path("data")
pd.set_option("display.width", 200)

train_raw = pd.read_csv(DATA / "train-test.csv", parse_dates=["date"])
val_raw = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])


# Diccionario ciudad -> coordenadas, construido con train y validation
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


def construir_features(df, incluir_extra=True):
    X = pd.DataFrame(index=df.index)

    # Coordenadas: del archivo si vienen, si no por diccionario de ciudad
    if "pickup_lat" in df.columns:
        plat, plon = df["pickup_lat"], df["pickup_lon"]
        dlat, dlon = df["delivery_lat"], df["delivery_lon"]
    else:
        plat = df["pickup"].map(CITY["lat"])
        plon = df["pickup"].map(CITY["lon"])
        dlat = df["delivery"].map(CITY["lat"])
        dlon = df["delivery"].map(CITY["lon"])

    X["pickup_lat"] = plat
    X["pickup_lon"] = plon
    X["delivery_lat"] = dlat
    X["delivery_lon"] = dlon
    X["delta_lat"] = dlat - plat
    X["delta_lon"] = dlon - plon

    hav = haversine(plat, plon, dlat, dlon)
    X["haversine"] = hav
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["ratio"] = df["distance"] / hav

    X["weight"] = df["weight"]

    fecha = df["date"]
    X["trend"] = (fecha - ORIGEN).dt.days
    X["dow"] = fecha.dt.dayofweek
    X["month"] = fecha.dt.month
    X["day_of_year"] = fecha.dt.dayofyear
    X["is_weekend"] = (fecha.dt.dayofweek >= 5).astype(int)

    for eq in EQUIPOS:
        X[f"eq_{eq.replace(' ', '_')}"] = (df["equipment"] == eq).astype(int)

    if incluir_extra:
        for c in EXTRA:
            X[c] = df[c] if c in df.columns else np.nan

    return X


def evaluar(y_real, y_pred, nombre):
    return {
        "modelo": nombre,
        "MAE": mean_absolute_error(y_real, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_real, y_pred)),
        "MAPE%": np.mean(np.abs((y_real - y_pred) / y_real)) * 100,
    }


# Split temporal: enero-agosto entrena, septiembre-octubre valida
CORTE = pd.Timestamp("2025-09-01")
tr = train_raw[train_raw["date"] < CORTE].copy()
va = train_raw[train_raw["date"] >= CORTE].copy()

print(f"Entrenamiento: {len(tr):,} filas   {tr['date'].min().date()} a {tr['date'].max().date()}")
print(f"Validacion   : {len(va):,} filas   {va['date'].min().date()} a {va['date'].max().date()}")

y_tr_usd = tr["posted_rate"].values
y_va_usd = va["posted_rate"].values
y_tr_rpm = (tr["posted_rate"] / tr["distance"]).values
d_va = va["distance"].values

resultados = []


# Baseline 1: siempre la mediana en dolares
pred = np.full(len(va), np.median(y_tr_usd))
resultados.append(evaluar(y_va_usd, pred, "Baseline mediana $"))

# Baseline 2: mediana de tarifa por milla, multiplicada por la distancia
pred = np.median(y_tr_rpm) * d_va
resultados.append(evaluar(y_va_usd, pred, "Baseline mediana $/milla"))


def entrenar(X_tr, y_tr, X_va, objetivo, nombre, recorte=None):
    y = y_tr.copy()
    if recorte is not None:
        y = np.clip(y, None, np.quantile(y, recorte))
    modelo = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.06, max_depth=6, random_state=42
    )
    modelo.fit(X_tr, y)
    salida = modelo.predict(X_va)
    if objetivo == "rpm":
        salida = salida * d_va
    resultados.append(evaluar(y_va_usd, salida, nombre))
    return modelo


X_tr_full = construir_features(tr, incluir_extra=True)
X_va_full = construir_features(va, incluir_extra=True)
X_tr_slim = construir_features(tr, incluir_extra=False)
X_va_slim = construir_features(va, incluir_extra=False)

# A: predice dolares directo
entrenar(X_tr_full, y_tr_usd, X_va_full, "usd", "A. GBM -> dolares")

# B: predice tarifa por milla y multiplica
entrenar(X_tr_full, y_tr_rpm, X_va_full, "rpm", "B. GBM -> $/milla")

# C: igual que B pero sin market_index ni quote_signal
entrenar(X_tr_slim, y_tr_rpm, X_va_slim, "rpm", "C. B sin extras")

# D: igual que B pero recortando el 0.5% mas alto en entrenamiento
entrenar(X_tr_full, y_tr_rpm, X_va_full, "rpm", "D. B con recorte p99.5", recorte=0.995)


tabla = pd.DataFrame(resultados).set_index("modelo")
print("\n" + "=" * 70)
print("RESULTADOS EN SEPTIEMBRE-OCTUBRE (todo en dolares)")
print("=" * 70)
print(tabla.round(2).to_string())

mejor = tabla["MAE"].idxmin()
base = tabla.loc["Baseline mediana $", "MAE"]
print(f"\nMejor por MAE: {mejor}")
print(f"Mejora contra el baseline tonto: {(1 - tabla.loc[mejor, 'MAE'] / base):.1%}")

dif = tabla.loc["C. B sin extras", "MAE"] - tabla.loc["B. GBM -> $/milla", "MAE"]
print(f"\nCosto de quitar market_index y quote_signal: {dif:+.2f} dolares de MAE")
print(f"En porcentaje: {dif / tabla.loc['B. GBM -> $/milla', 'MAE']:+.1%}")


# Importancia por permutacion sobre el modelo B
from sklearn.inspection import permutation_importance

modelo_b = HistGradientBoostingRegressor(
    max_iter=400, learning_rate=0.06, max_depth=6, random_state=42
).fit(X_tr_full, y_tr_rpm)

imp = permutation_importance(
    modelo_b, X_va_full, (va["posted_rate"] / va["distance"]).values,
    n_repeats=5, random_state=42, scoring="neg_mean_absolute_error"
)
orden = pd.Series(imp.importances_mean, index=X_tr_full.columns).sort_values(ascending=False)
print("\n" + "=" * 70)
print("IMPORTANCIA POR PERMUTACION (modelo B)")
print("=" * 70)
print(orden.head(12).round(4).to_string())