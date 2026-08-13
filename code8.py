import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from pathlib import Path

OUT = Path("report_figures")
OUT.mkdir(exist_ok=True)

TEAL = "#064A56"
AMBER = "#C88A2E"
GRAY = "#9AA5A8"

bloques = [
    ("2025-01-01", "2025-08-31", "Internal training\n38,477 rows", TEAL, 1),
    ("2025-09-01", "2025-10-31", "Internal validation\n9,523 rows", AMBER, 1),
    ("2025-01-01", "2025-10-31", "Refit for production\n48,000 rows", TEAL, 0),
    ("2025-11-01", "2025-12-31", "Scored set\n12,000 rows", GRAY, 0),
]

fig, ax = plt.subplots(figsize=(10, 3.4))

for inicio, fin, etiqueta, color, fila in bloques:
    x0 = mdates.date2num(pd.Timestamp(inicio))
    x1 = mdates.date2num(pd.Timestamp(fin))
    y = 0.55 if fila else 0.12
    ax.add_patch(Rectangle((x0, y), x1 - x0, 0.28, facecolor=color,
                           edgecolor="white", linewidth=1.5, alpha=0.9))
    ax.text((x0 + x1) / 2, y + 0.14, etiqueta, ha="center", va="center",
            color="white", fontsize=9, fontweight="bold")

corte = mdates.date2num(pd.Timestamp("2025-11-01"))
ax.axvline(corte, color="#A32D2D", linestyle="--", linewidth=1.2)
ax.text(corte, 0.94, "labels end", ha="left", fontsize=8.5, color="#A32D2D")

ax.text(mdates.date2num(pd.Timestamp("2024-12-20")), 0.69, "Model\nselection",
        ha="right", va="center", fontsize=9)
ax.text(mdates.date2num(pd.Timestamp("2024-12-20")), 0.26, "Final\nmodel",
        ha="right", va="center", fontsize=9)

ax.set_xlim(mdates.date2num(pd.Timestamp("2024-11-20")),
            mdates.date2num(pd.Timestamp("2026-01-10")))
ax.set_ylim(0, 1.05)
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.set_yticks([])
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#9DAFB3")
ax.set_title("Temporal split mirrors the two-month forecast horizon of the real task",
             loc="left", fontweight="bold", fontsize=11.5, pad=10)

fig.tight_layout()
fig.savefig(OUT / "fig4_temporal_split.png", dpi=160, bbox_inches="tight")
print(f"Figura generada: {OUT / 'fig4_temporal_split.png'}")