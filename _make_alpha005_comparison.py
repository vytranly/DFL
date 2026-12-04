"""
Tạo biểu đồ so sánh 3 thuật toán: Gossip, FedAvg, FedProx (best)
CIFAR-10 · alpha=0.05 · scale_free · 100 rounds
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import numpy as np
import os

RES = "results"
OUT = f"{RES}/alpha005_3algo_comparison.png"

FILES = {
    "Gossip":   f"{RES}/alpha005_cifar_Gossip_result.csv",
    "FedAvg":   f"{RES}/alpha005_cifar_FedAvg_result.csv",
    "FedProx":  f"{RES}/alpha005_cifar_FedProx_local_agg_result.csv",
}
COLORS = {"Gossip": "#2196F3", "FedAvg": "#FF9800", "FedProx": "#4CAF50"}
LINES  = {"Gossip": "-",       "FedAvg": "--",       "FedProx": "-"}
LW     = {"Gossip": 2.0,       "FedAvg": 2.0,        "FedProx": 2.5}

data = {}
for name, path in FILES.items():
    if os.path.exists(path):
        data[name] = pd.read_csv(path)
    else:
        print(f"[WARN] missing: {path}")

fig = plt.figure(figsize=(16, 10))
fig.suptitle(
    "Gossip  vs  FedAvg  vs  FedProx  —  CIFAR-10  ·  α=0.05  ·  scale_free  ·  100 rounds",
    fontsize=14, fontweight="bold", y=0.99
)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32)
ax_f1  = fig.add_subplot(gs[0, :])      # row 0: F1 curves full width
ax_std = fig.add_subplot(gs[1, 0])      # std / variance
ax_bar = fig.add_subplot(gs[1, 1])      # final bar
ax_sp  = fig.add_subplot(gs[1, 2])      # client spread

client_cols = None

for name, df in data.items():
    col  = COLORS[name]
    ls   = LINES[name]
    lw   = LW[name]
    rds  = df["round"].tolist()
    f1   = df["mean_f1"].tolist()
    std  = df["std_f1"].tolist()

    # F1 curves + shade
    ax_f1.plot(rds, f1, color=col, lw=lw, ls=ls, label=name)
    ax_f1.fill_between(rds,
        [v - s for v, s in zip(f1, std)],
        [v + s for v, s in zip(f1, std)],
        alpha=0.10, color=col)

    # Std curves
    ax_std.plot(rds, std, color=col, lw=1.8, ls=ls, label=name)

    # Client spread
    if client_cols is None:
        client_cols = [c for c in df.columns if c.startswith("f1_client_")]
    if client_cols:
        ax_sp.plot(rds, df[client_cols].min(axis=1).tolist(),
                   color=col, lw=1.2, ls=":", alpha=0.8)
        ax_sp.plot(rds, df[client_cols].max(axis=1).tolist(),
                   color=col, lw=1.2, ls=ls, label=f"{name} (min–max)")

# Final bar
names_bar = list(data.keys())
f1_last  = [data[n].iloc[-1]["mean_f1"] for n in names_bar]
std_last = [data[n].iloc[-1]["std_f1"]  for n in names_bar]
cols_bar = [COLORS[n] for n in names_bar]
x = range(len(names_bar))
bars = ax_bar.bar(x, f1_last, color=cols_bar,
                  yerr=std_last, capsize=6,
                  error_kw={"linewidth": 1.5, "ecolor": "#333"})
for bar, val, s in zip(bars, f1_last, std_last):
    ax_bar.text(bar.get_x() + bar.get_width()/2,
                val + s + 0.012, f"{val:.4f}",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
ax_bar.set_xticks(x); ax_bar.set_xticklabels(names_bar, fontsize=11)
ax_bar.axhline(0.75, color="red", ls="--", lw=1.1, alpha=0.6, label="Target 0.75")
ax_bar.set_ylim(0, 0.85); ax_bar.set_ylabel("F1-macro", fontsize=10)
ax_bar.set_title("Final F1 (round 100)", fontsize=11, fontweight="bold")
ax_bar.grid(axis="y", ls="--", alpha=0.4); ax_bar.legend(fontsize=9)

# Format F1 main
ax_f1.axhline(0.75, color="red", ls="--", lw=1.0, alpha=0.5, label="Target 0.75")
ax_f1.set_title("F1-macro theo round  (mean ± std shade)", fontsize=12, fontweight="bold")
ax_f1.set_xlabel("Round"); ax_f1.set_ylabel("F1-macro")
ax_f1.set_ylim(0, 0.80); ax_f1.grid(True, alpha=0.3)
ax_f1.legend(fontsize=12, loc="upper left")

ax_std.set_title("Std F1  (Variance giữa 10 clients)", fontsize=11, fontweight="bold")
ax_std.set_xlabel("Round"); ax_std.set_ylabel("Std F1")
ax_std.grid(True, alpha=0.3); ax_std.legend(fontsize=9)

ax_sp.set_title("Client spread: min & max F1", fontsize=11, fontweight="bold")
ax_sp.set_xlabel("Round"); ax_sp.set_ylabel("F1-macro")
ax_sp.grid(True, alpha=0.3); ax_sp.legend(fontsize=8, ncol=1)

# Summary box
summary_lines = []
for n, df in data.items():
    f50 = df[df["round"]==50]["mean_f1"].values
    f50 = f50[0] if len(f50) else float("nan")
    f100 = df.iloc[-1]["mean_f1"]
    std  = df.iloc[-1]["std_f1"]
    summary_lines.append(f"{n:<10} F1@50={f50:.4f}  F1@100={f100:.4f}  Std={std:.4f}")

fig.text(0.01, 0.01, "\n".join(summary_lines),
         fontsize=9, family="monospace",
         va="bottom", color="#333")

plt.savefig(OUT, dpi=140, bbox_inches="tight")
print(f"[SAVED] {OUT}")

# Print table
print(f"\n{'Algo':<12} {'F1@r10':>8} {'F1@r30':>8} {'F1@r50':>8} {'F1@r100':>8} {'Std@100':>8}")
print("-" * 55)
for n, df in data.items():
    def g(r):
        v = df[df["round"]==r]["mean_f1"].values
        return f"{v[0]:.4f}" if len(v) else "  N/A"
    print(f"{n:<12} {g(10):>8} {g(30):>8} {g(50):>8} "
          f"{df.iloc[-1]['mean_f1']:>8.4f} {df.iloc[-1]['std_f1']:>8.4f}")
