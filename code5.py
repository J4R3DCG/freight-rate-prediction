import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("data")
OUT = Path("diagnostico")
OUT.mkdir(exist_ok=True)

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


def features_sin_tiempo(df):
    """Todo menos las variables de calendario. El tiempo lo maneja el modelo lineal."""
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

    for eq in EQUIPOS:
        X[f"eq_{eq.replace(' ', '_')}"] = (df["equipment"] == eq).astype(int)

    for c in EXTRA:
        X[c] = df[c] if c in df.columns else np.nan
    return X


def matriz_tiempo(fechas, fourier=False):
    """Diseno para el modelo lineal: tendencia continua + dia de semana + estacionalidad opcional."""
    t = (fechas - ORIGEN).dt.days.values.astype(float)
    dow = fechas.dt.dayofweek.values
    cols = [t] + [(dow == d).astype(float) for d in range(1, 7)]
    if fourier:
        ang = 2 * np.pi * fechas.dt.dayofyear.values / 365.25
        cols += [np.sin(ang), np.cos(ang)]
    return np.column_stack(cols)


def evaluar(y_real, y_pred, nombre):
    return {
        "modelo": nombre,
        "MAE": mean_absolute_error(y_real, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_real, y_pred)),
        "MAPE%": np.mean(np.abs((y_real - y_pred) / y_real)) * 100,
    }


CORTE = pd.Timestamp("2025-09-01")
tr = train_raw[train_raw["date"] < CORTE].copy()
va = train_raw[train_raw["date"] >= CORTE].copy()

y_tr_rpm = (tr["posted_rate"] / tr["distance"]).values
TOPE = np.quantile(y_tr_rpm, 0.995)
y_tr_rpm = np.clip(y_tr_rpm, None, TOPE)
y_va_usd = va["posted_rate"].values
d_va = va["distance"].values

X_tr = features_sin_tiempo(tr)
X_va = features_sin_tiempo(va)

GBM = dict(max_iter=400, learning_rate=0.06, max_depth=6, random_state=42)
resultados = []


def hibrido(fourier, nombre):
    """Ajusta factor temporal lineal, quita su efecto, entrena GBM sobre el residuo."""
    Z_tr = matriz_tiempo(tr["date"], fourier)
    lin = LinearRegression().fit(Z_tr, y_tr_rpm)

    nivel = lin.predict(Z_tr).mean()
    factor_tr = lin.predict(Z_tr) / nivel
    y_plano = y_tr_rpm / factor_tr

    gbm = HistGradientBoostingRegressor(**GBM).fit(X_tr, y_plano)

    factor_va = lin.predict(matriz_tiempo(va["date"], fourier)) / nivel
    pred = gbm.predict(X_va) * factor_va * d_va
    resultados.append(evaluar(y_va_usd, pred, nombre))
    return lin, gbm, nivel


# Referencia: el modelo D del paso 4, con el tiempo dentro del GBM
X_tr_t = X_tr.copy()
X_va_t = X_va.copy()
for X, df in ((X_tr_t, tr), (X_va_t, va)):
    X["trend"] = (df["date"] - ORIGEN).dt.days
    X["dow"] = df["date"].dt.dayofweek
    X["month"] = df["date"].dt.month
    X["day_of_year"] = df["date"].dt.dayofyear
ref = HistGradientBoostingRegressor(**GBM).fit(X_tr_t, y_tr_rpm)
resultados.append(evaluar(y_va_usd, ref.predict(X_va_t) * d_va, "D. tiempo dentro del GBM"))

lin_e, gbm_e, nivel_e = hibrido(False, "E. hibrido: tendencia + dia semana")
lin_f, gbm_f, nivel_f = hibrido(True, "F. hibrido + estacionalidad anual")

tabla = pd.DataFrame(resultados).set_index("modelo")
print("=" * 74)
print("VALIDACION EN SEPTIEMBRE-OCTUBRE (dolares)")
print("=" * 74)
print(tabla.round(2).to_string())

ganador = tabla["MAE"].idxmin()
print(f"\nMejor por MAE: {ganador}")
print(f"Contra el modelo D: {tabla.loc[ganador,'MAE'] - tabla.loc['D. tiempo dentro del GBM','MAE']:+.2f} dolares")

print("\nCoeficientes del modelo lineal E:")
print(f"  tendencia: {lin_e.coef_[0]:+.6f} $/milla por dia")
for i, d in enumerate(["mar", "mie", "jue", "vie", "sab", "dom"]):
    print(f"  {d} (vs lun): {lin_e.coef_[1+i]:+.4f}")


print("\n" + "=" * 74)
print("DICIEMBRE CON CADA VARIANTE")
print("=" * 74)

X_dec = features_sin_tiempo(dec_raw)
d_dec = dec_raw["distance"].values
curvas = {}

for nombre, lin, gbm, nivel, fou in (
    ("E. tendencia + dia semana", lin_e, gbm_e, nivel_e, False),
    ("F. + estacionalidad anual", lin_f, gbm_f, nivel_f, True),
):
    factor = lin.predict(matriz_tiempo(dec_raw["date"], fou)) / nivel
    usd = gbm.predict(X_dec) * factor * d_dec
    curvas[nombre] = usd
    print(f"\n{nombre}")
    print(f"  min ${usd.min():,.2f}   max ${usd.max():,.2f}   rango ${usd.max()-usd.min():,.2f}"
          f"  ({(usd.max()-usd.min())/usd.mean():.2%})")
    print(f"  promedio ${usd.mean():,.2f}   valores distintos: {len(np.unique(usd.round(2)))}")

print("\nReferencia paso 5: rango $5.15 (0.61%), 4 valores distintos, promedio $850.27")
print("Ancla del EDA: ~$857")


fig, ax = plt.subplots(figsize=(11, 4.5))
for nombre, usd in curvas.items():
    ax.plot(dec_raw["date"], usd, marker="o", markersize=3, label=nombre)
ax.set_title("Diciembre: comparacion de variantes")
ax.set_ylabel("USD")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "diciembre_variantes.png", dpi=140)
print(f"\nGrafica: {OUT / 'diciembre_variantes.png'}")