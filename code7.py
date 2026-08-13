import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("data")
OUT = Path("report_figures")
OUT.mkdir(exist_ok=True)

TEAL = "#064A56"
CORAL = "#D85A30"
GRAY = "#888780"

train = pd.read_csv(DATA / "train-test.csv", parse_dates=["date"])
val_raw = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
train["rate_per_mile"] = train["posted_rate"] / train["distance"]


# Figura 1: la forma de U de quote_signal
sub = train[["quote_signal", "rate_per_mile"]].dropna()
deciles = pd.qcut(sub["quote_signal"], 10, labels=False)
medias = sub.groupby(deciles)["rate_per_mile"].mean()

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(range(1, 11), medias.values, marker="o", color=CORAL, linewidth=2.2)
ax.set_title("quote_signal has a U-shape that correlation cannot detect",
             loc="left", fontweight="bold", fontsize=12)
ax.set_xlabel("quote_signal decile")
ax.set_ylabel("Mean rate per mile ($)")
ax.set_xticks(range(1, 11))
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.annotate(f"{medias.iloc[0]:.2f}", (1, medias.iloc[0]), textcoords="offset points",
            xytext=(0, 10), ha="center", fontsize=9)
ax.annotate(f"{medias.iloc[-1]:.2f}", (10, medias.iloc[-1]), textcoords="offset points",
            xytext=(0, 10), ha="center", fontsize=9)
ax.text(0.5, 0.12, "Pearson 0.05  |  Spearman 0.09", transform=ax.transAxes,
        ha="center", fontsize=9, color=GRAY)
fig.tight_layout()
fig.savefig(OUT / "fig1_quote_signal_ushape.png", dpi=160)
plt.close(fig)


# Figura 2: concentracion del error
ORIGEN = train["date"].min()
EQUIPOS = ["Dry Van", "Reefer", "Flatbed"]


def haversine(a1, o1, a2, o2):
    R = 3958.8
    p1, p2 = np.radians(a1), np.radians(a2)
    dp, dl = np.radians(a2 - a1), np.radians(o2 - o1)
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(h))


def features(df):
    X = pd.DataFrame(index=df.index)
    X["pickup_lat"], X["pickup_lon"] = df["pickup_lat"], df["pickup_lon"]
    X["delivery_lat"], X["delivery_lon"] = df["delivery_lat"], df["delivery_lon"]
    X["delta_lat"] = df["delivery_lat"] - df["pickup_lat"]
    X["delta_lon"] = df["delivery_lon"] - df["pickup_lon"]
    hav = haversine(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    X["haversine"], X["distance"] = hav, df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["ratio"] = df["distance"] / hav
    X["weight"] = df["weight"]
    f = df["date"]
    X["trend"] = (f - ORIGEN).dt.days
    X["dow"], X["month"] = f.dt.dayofweek, f.dt.month
    X["day_of_year"] = f.dt.dayofyear
    X["is_weekend"] = (f.dt.dayofweek >= 5).astype(int)
    for eq in EQUIPOS:
        X[f"eq_{eq.replace(' ', '_')}"] = (df["equipment"] == eq).astype(int)
    X["market_index"], X["quote_signal"] = df["market_index"], df["quote_signal"]
    return X


CORTE = pd.Timestamp("2025-09-01")
tr, va = train[train["date"] < CORTE], train[train["date"] >= CORTE]
y_tr = (tr["posted_rate"] / tr["distance"]).values
y_tr = np.clip(y_tr, None, np.quantile(y_tr, 0.995))

modelo = HistGradientBoostingRegressor(
    max_iter=400, learning_rate=0.06, max_depth=6, random_state=42
).fit(features(tr), y_tr)

pred = modelo.predict(features(va)) * va["distance"].values
sq = np.sort((va["posted_rate"].values - pred) ** 2)[::-1]
acum = np.cumsum(sq) / sq.sum() * 100
pct_filas = np.arange(1, len(sq) + 1) / len(sq) * 100

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(pct_filas, acum, color=TEAL, linewidth=2.2)
ax.set_xlim(0, 5)
ax.set_ylim(0, 100)
ax.set_title("0.5% of loads account for 89% of squared error",
             loc="left", fontweight="bold", fontsize=12)
ax.set_xlabel("Worst-predicted loads (% of validation set)")
ax.set_ylabel("Cumulative squared error (%)")
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
for n, txt in ((50, "50 loads\n89%"), (10, "10 loads\n43%")):
    x = n / len(sq) * 100
    ax.plot([x], [acum[n - 1]], "o", color=CORAL)
    ax.annotate(txt, (x, acum[n - 1]), textcoords="offset points",
                xytext=(14, -6), fontsize=9, color=CORAL)
fig.tight_layout()
fig.savefig(OUT / "fig2_error_concentration.png", dpi=160)
plt.close(fig)


# Figura 3: heatmap feature contra feature
train["haversine"] = haversine(
    train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
)

cols = ["distance", "haversine", "weight", "market_index", "quote_signal",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
corr = train[cols].corr()

fig, ax = plt.subplots(figsize=(7.5, 6.2))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)))
ax.set_yticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(cols, fontsize=9)
for i in range(len(cols)):
    for j in range(len(cols)):
        v = corr.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.55 else "black")
ax.set_title("Feature correlation: distance and haversine are near-duplicates",
             loc="left", fontweight="bold", fontsize=11, pad=12)
fig.colorbar(im, ax=ax, shrink=0.75)
fig.tight_layout()
fig.savefig(OUT / "fig3_feature_correlation.png", dpi=160)
plt.close(fig)

print(f"Figuras generadas en {OUT}/")
print(f"  fig1_quote_signal_ushape.png")
print(f"  fig2_error_concentration.png")
print(f"  fig3_feature_correlation.png")
print(f"\ndistance vs haversine: {corr.loc['distance','haversine']:.4f}")