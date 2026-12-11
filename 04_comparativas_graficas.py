from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

modelos = [
    "Persistencia\n(Baseline)",
    "LinearRegression",
    "DecisionTree\n(depth=12)",
    "RandomForest\n(n=40, depth=12)",
]

val_mae = [1.665188, 1.697397, 1.613906, 1.598000]
test_mae = [1.711490, 1.758057, 1.654529, 1.640011]

val_rmse = [2.707217, 2.550672, 2.467581, 2.442991]
test_rmse = [2.814970, 2.639211, 2.537581, 2.512728]

x = np.arange(len(modelos))
width = 0.35

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

rects1 = axes[0].bar(x - width / 2, val_mae, width, label="Validación (2025)")
rects2 = axes[0].bar(x + width / 2, test_mae, width, label="Test (2026)")
axes[0].set_title("Comparativa de MAE (menor es mejor)")
axes[0].set_ylabel("MAE (bicicletas)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(modelos, rotation=15, ha="right")
axes[0].set_ylim(0, 2.05)
axes[0].grid(axis="y", alpha=0.25)
axes[0].legend()
for r in rects1:
    axes[0].annotate(
        f"{r.get_height():.3f}",
        xy=(r.get_x() + r.get_width() / 2, r.get_height()),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
    )
for r in rects2:
    axes[0].annotate(
        f"{r.get_height():.3f}",
        xy=(r.get_x() + r.get_width() / 2, r.get_height()),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
    )

rects3 = axes[1].bar(x - width / 2, val_rmse, width, label="Validación (2025)")
rects4 = axes[1].bar(x + width / 2, test_rmse, width, label="Test (2026)")
axes[1].set_title("Comparativa de RMSE (menor es mejor)")
axes[1].set_ylabel("RMSE (bicicletas)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(modelos, rotation=15, ha="right")
axes[1].set_ylim(0, 3.25)
axes[1].grid(axis="y", alpha=0.25)
axes[1].legend()
for r in rects3:
    axes[1].annotate(
        f"{r.get_height():.3f}",
        xy=(r.get_x() + r.get_width() / 2, r.get_height()),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
    )
for r in rects4:
    axes[1].annotate(
        f"{r.get_height():.3f}",
        xy=(r.get_x() + r.get_width() / 2, r.get_height()),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
    )

plt.tight_layout()
out_file = FIG_DIR / "04_comparativa_modelos.png"
plt.savefig(out_file, dpi=150)
plt.close()
print(f"Gráfico guardado en: {out_file}")