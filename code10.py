"""
Regenera todos los numeros de la seccion 8 del reporte usando el pipeline
exacto de code6.py, para que el reporte completo sea consistente.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor

DATA = Path("data")
pd.set_option("display.width", 220)

train_raw = pd.read_csv(DATA / "train-test.csv", parse_dates=["date"])
val_raw = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])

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
    """Identica a la de code6.py. No modificar."""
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
    X["trend"] = (f - ORIGEN).dt.days
    X["month"] = f.dt.month
    X["day_of_year"] = f.dt.dayofyear

    for eq in EQUIPOS:
        X[f"eq_{eq.replace(' ', '_')}"] = (df["equipment"] == eq).astype(int)
    for c in EXTRA:
        X[c] = df[c] if c in df.columns else np.nan
    return X


def seccion(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


# Ventana de validacion interna, igual que en code6.py
CORTE = pd.Timestamp("2025-09-01")
tr = train_raw[train_raw["date"] < CORTE].copy()
va = train_raw[train_raw["date"] >= CORTE].copy()

rpm_tr = (tr["posted_rate"] / tr["distance"]).values
y_tr = np.clip(rpm_tr, None, np.quantile(rpm_tr, 0.995))

modelo = HistGradientBoostingRegressor(**GBM).fit(construir(tr), y_tr)

va["pred"] = modelo.predict(construir(va)) * va["distance"].values
va["err"] = va["pred"] - va["posted_rate"]
va["abs_err"] = va["err"].abs()
va["ape"] = (va["abs_err"] / va["posted_rate"]) * 100

n = len(va)
mae = va["abs_err"].mean()
medae = va["abs_err"].median()

seccion("CONTROL: debe coincidir con code6.py")
print(f"MAE {mae:.2f}   RMSE {np.sqrt((va['err']**2).mean()):.2f}   MAPE {va['ape'].mean():.2f}%")
print(f"Filas de validacion: {n:,}")
print(f"Tarifa promedio en la ventana: ${va['posted_rate'].mean():,.2f}")


seccion("8.1 EXACTITUD POR TIPO DE EQUIPO")
filas = []
for eq in EQUIPOS:
    g = va[va["equipment"] == eq]
    filas.append({
        "Equipment": eq, "Loads": len(g),
        "MAE": g["abs_err"].mean(), "MedAE": g["abs_err"].median(),
        "MAPE": g["ape"].mean(), "MedAPE": g["ape"].median(),
        "Actual $/mi": (g["posted_rate"] / g["distance"]).mean(),
        "Pred $/mi": (g["pred"] / g["distance"]).mean(),
    })
print(pd.DataFrame(filas).round(3).to_string(index=False))


seccion("8.2 EXACTITUD POR RANGO DE DISTANCIA")
cortes = [0, 250, 500, 1000, 1500, np.inf]
nombres = ["Under 250 mi", "250 to 500", "500 to 1,000", "1,000 to 1,500", "Over 1,500"]
va["banda"] = pd.cut(va["distance"], cortes, labels=nombres)
total_abs = va["abs_err"].sum()

filas = []
for b in nombres:
    g = va[va["banda"] == b]
    filas.append({
        "Band": b, "Loads": len(g),
        "MAE": g["abs_err"].mean(), "MAPE": g["ape"].mean(), "MedAPE": g["ape"].median(),
        "Bias %": g["err"].mean() / g["posted_rate"].mean() * 100,
        "Share of error %": g["abs_err"].sum() / total_abs * 100,
        "Error per mile": g["abs_err"].mean() / g["distance"].mean(),
    })
print(pd.DataFrame(filas).round(3).to_string(index=False))
print(f"\nCargas sobre 1,500 mi: {(va['distance']>1500).mean():.1%} de las filas")


seccion("8.3 ESTABILIDAD EN EL HORIZONTE")
for mes, etiqueta in ((9, "Septiembre"), (10, "Octubre")):
    g = va[va["date"].dt.month == mes]
    print(f"{etiqueta}: MAE {g['abs_err'].mean():.2f}   ({len(g):,} cargas)")
sep = va[va["date"].dt.month == 9]["abs_err"].mean()
oct_ = va[va["date"].dt.month == 10]["abs_err"].mean()
print(f"Diferencia: {(oct_/sep - 1):.1%}")

va["semana"] = ((va["date"] - CORTE).dt.days // 7) + 1
sem = va.groupby("semana").agg(mae=("abs_err", "mean"), medae=("abs_err", "median"), n=("abs_err", "size"))
print("\nPor semana desde el corte:")
print(sem.round(2).to_string())
p_mae = np.polyfit(sem.index, sem["mae"], 1)
p_med = np.polyfit(sem.index, sem["medae"], 1)
print(f"\nPendiente sobre MAE   : {p_mae[0]:+.2f} $/semana  ({p_mae[0]/sem['mae'].mean():+.2%} del MAE promedio)")
print(f"Pendiente sobre MedAE : {p_med[0]:+.2f} $/semana")


seccion("8.4 CALIBRACION")
va["bin_pred"] = pd.qcut(va["pred"], 20, labels=False)
cal = va.groupby("bin_pred").agg(pred=("pred", "mean"), real=("posted_rate", "mean"), n=("pred", "size"))
cal["desv %"] = (cal["pred"] / cal["real"] - 1) * 100
print("Agrupado por prediccion, 20 bins:")
print(cal.round(2).to_string())
print(f"\nDesviacion absoluta maxima: {cal['desv %'].abs().max():.2f}%")
ultimo = cal.iloc[-1]
print(f"Bin mas alto: prediccion ${ultimo['pred']:,.2f} contra real ${ultimo['real']:,.2f} "
      f"({(ultimo['pred']/ultimo['real']-1):+.2%})")

va["dec_real"] = pd.qcut(va["posted_rate"], 10, labels=False)
top = va[va["dec_real"] == 9]
print(f"\nAgrupado por valor real, decil superior:")
print(f"  real promedio      ${top['posted_rate'].mean():,.2f}")
print(f"  prediccion promedio ${top['pred'].mean():,.2f}")
print(f"  diferencia          {(top['pred'].mean()/top['posted_rate'].mean()-1):+.2%}")

print("\nComparacion de cuantiles:")
for q in (0.05, 0.25, 0.50, 0.75, 0.95):
    a, p = va["posted_rate"].quantile(q), va["pred"].quantile(q)
    print(f"  p{q*100:>4.0f}: real ${a:>10,.2f}   pred ${p:>10,.2f}   ({p/a-1:+.2%})")
print(f"\nDesviacion estandar predicha / real: {va['pred'].std()/va['posted_rate'].std():.1%}")
print(f"Maximo predicho ${va['pred'].max():,.2f} contra real ${va['posted_rate'].max():,.2f}")


seccion("8.5 SESGO")
me = va["err"].mean()
se = va["err"].std(ddof=1) / np.sqrt(n)
print(f"Error medio con signo : ${me:,.2f}  ({me/va['posted_rate'].mean():+.2%})")
print(f"Error estandar        : ${se:,.2f}")
print(f"Estadistico t         : {me/se:.2f}")
print(f"Error mediano         : ${va['err'].median():,.2f}")
print(f"Predicciones altas    : {(va['err']>0).mean():.1%}")
print(f"Predicciones bajas    : {(va['err']<0).mean():.1%}")

sin_top = va[va["dec_real"] < 9]
print(f"\nQuitando el decil superior de valores reales:")
print(f"  error medio ${sin_top['err'].mean():,.2f}  ({sin_top['err'].mean()/sin_top['posted_rate'].mean():+.2%})")

k = va["posted_rate"].sum() / va["pred"].sum()
esc = va["pred"] * k
mae_esc = (esc - va["posted_rate"]).abs().mean()
med_esc = (esc - va["posted_rate"]).abs().median()
print(f"\nPrueba de multiplicador: factor {k:.4f}")
print(f"  MAE   {mae:.2f} -> {mae_esc:.2f}  ({mae_esc/mae-1:+.1%})")
print(f"  MedAE {medae:.2f} -> {med_esc:.2f}  ({med_esc/medae-1:+.1%})")
print("  Cierra el sesgo agregado pero empeora el error tipico.")


seccion("8.6 QUE SIGNIFICA EL MAE")
print(f"MAE   ${mae:,.2f}  ({mae/va['posted_rate'].mean():.2%} de la carga promedio)")
print(f"MedAE ${medae:,.2f}  ({medae/va['posted_rate'].median():.2%} de la carga mediana)")
print("\nProporcion de cargas dentro de:")
for u in (50, 100, 200):
    print(f"  ${u:>3}          : {(va['abs_err']<=u).mean():.1%}")
for p in (3, 5, 10):
    print(f"  {p:>2}% del real : {(va['ape']<=p).mean():.1%}")

base = np.median(rpm_tr) * va["distance"].values
mae_base = np.abs(base - va["posted_rate"].values).mean()
print(f"\nBaseline mediana $/milla x distancia: MAE ${mae_base:,.2f}")
print(f"Modelo                              : MAE ${mae:,.2f}")
print(f"Reduccion: ${mae_base-mae:,.2f} por carga  ({1-mae/mae_base:.1%})")
print(f"Extrapolado a 12,000 cargas: ${(mae_base-mae)*12000:,.0f}")

print(f"\nTotal predicho ${va['pred'].sum():,.0f} contra real ${va['posted_rate'].sum():,.0f} "
      f"({va['pred'].sum()/va['posted_rate'].sum()-1:+.2%})")

peores = va.nlargest(50, "abs_err")
print(f"\nLas 50 peores cargas ({50/n:.2%} del total):")
print(f"  parte del error absoluto  : {peores['abs_err'].sum()/total_abs:.1%}")
print(f"  parte del error cuadratico: {(peores['err']**2).sum()/(va['err']**2).sum():.1%}")
print(f"  cuantas son subestimaciones: {(peores['err']<0).sum()} de 50")
resto = va.drop(peores.index)
print(f"  MAE sin ellas: ${resto['abs_err'].mean():,.2f}")


seccion("8.7 COHERENCIA DE LOS ENTREGABLES")
rpm_full = (train_raw["posted_rate"] / train_raw["distance"]).values
final = HistGradientBoostingRegressor(**GBM).fit(
    construir(train_raw), np.clip(rpm_full, None, np.quantile(rpm_full, 0.995))
)
pred_12k = np.maximum(final.predict(construir(val_raw)) * val_raw["distance"].values, 1.0)

print(f"Mediana predicha  ${np.median(pred_12k):,.2f}")
print(f"Mediana entrenada ${train_raw['posted_rate'].median():,.2f}")
print(f"Diferencia        {np.median(pred_12k)/train_raw['posted_rate'].median()-1:+.2%}")

print("\nCuantiles, 12,000 predichas contra 48,000 reales:")
for q in (0.05, 0.25, 0.50, 0.75, 0.95):
    a = train_raw["posted_rate"].quantile(q)
    p = np.quantile(pred_12k, q)
    print(f"  p{q*100:>4.0f}: pred ${p:>10,.2f}   train ${a:>10,.2f}   ({p/a-1:+.2%})")

print(f"\nDistancia promedio, conjunto calificado: {val_raw['distance'].mean():,.1f} mi")
print(f"Distancia promedio, entrenamiento       : {train_raw['distance'].mean():,.1f} mi")
print(f"\nMinimo ${pred_12k.min():,.2f}   maximo ${pred_12k.max():,.2f}")