"""
Chạy 3 thuật toán (Gossip, FedAvg, FedProx) với:
  - dataset: CIFAR-10
  - alpha:   0.05  (Non-IID cực mạnh)
  - rounds:  100
  - topology: scale_free
  - 10 clients

Output: results/alpha005_cifar_*.csv + results/alpha005_cifar_comparison.png
"""

import os, sys, copy, time
import torch, numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(__file__))
from main import make_cfg, run_single

SAVE_DIR = "./results"
os.makedirs(SAVE_DIR, exist_ok=True)

CONFIGS = [
    ("Gossip",           "gossip",  0.0, 0.0, "#2196F3"),
    ("FedAvg",           "fedavg",  0.0, 0.0, "#FF9800"),
    # FedProx chạy ở script 2 (terminal 2) song song
]

BASE = dict(
    dataset      = "cifar10",
    alpha        = 0.05,
    topology     = "scale_free",
    num_clients  = 10,
    num_rounds   = 100,
    local_epochs = 5,
    eval_every   = 1,
    batch_size   = 32,
    lr           = 0.01,
    size_mode    = "default",
)

results = {}

for label, algo, mu, mu_local, color in CONFIGS:
    algo_safe = label.replace("\n","_").replace(" ","_").replace("(","").replace(")","").replace("+","_")
    csv_path = f"{SAVE_DIR}/alpha005_cifar_{algo_safe}_result.csv"
    ckpt_path = f"{SAVE_DIR}/checkpoints/alpha005_cifar_{algo_safe}_ckpt.pt"
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    if os.path.exists(csv_path):
        print(f"\n[SKIP] {label} — CSV đã có, load từ {csv_path}")
        df = pd.read_csv(csv_path)
        results[label] = {"df": df, "color": color}
        continue

    print(f"\n{'='*60}")
    print(f"  Chạy: {label} | CIFAR-10 | alpha=0.05 | 100 rounds")
    print(f"{'='*60}")

    cfg = make_cfg(
        algorithm = algo,
        mu        = mu,
        mu_local  = mu_local,
        mu_agg    = mu,
        ckpt_path = ckpt_path,
        fresh     = False,
        **BASE,
    )

    t0 = time.time()
    tracker = run_single(cfg)
    elapsed = time.time() - t0

    df = tracker.to_dataframe()
    df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")
    print(f"  Time: {elapsed/60:.1f} min | Final F1={df.iloc[-1]['mean_f1']:.4f} | Std={df.iloc[-1]['std_f1']:.4f}")

    results[label] = {"df": df, "color": color}
    # xóa checkpoint sau khi xong
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

# ── Vẽ biểu đồ so sánh ───────────────────────────────────────────────
print("\n[PLOT] Generating comparison charts...")

fig = plt.figure(figsize=(18, 14))
fig.suptitle(
    "EXP: Gossip vs FedAvg vs FedProx\n"
    "CIFAR-10 · alpha=0.05 (Non-IID cực mạnh) · scale_free · 100 rounds",
    fontsize=14, fontweight="bold", y=0.98
)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

ax_f1  = fig.add_subplot(gs[0, :])   # row 0: F1 curves full width
ax_std = fig.add_subplot(gs[1, 0])   # row 1 col 0: variance
ax_bar = fig.add_subplot(gs[1, 1])   # row 1 col 1: final bar
ax_r10 = fig.add_subplot(gs[1, 2])   # row 1 col 2: F1 @ round 10–30 zoom
ax_sp  = fig.add_subplot(gs[2, 0])   # row 2: client spread
ax_cum = fig.add_subplot(gs[2, 1])   # row 2: cumulative comm
ax_rt  = fig.add_subplot(gs[2, 2])   # row 2: round time

ROUNDS = list(range(1, 101))
LABELS_CLEAN = []

for label, _, _, _, color in CONFIGS:
    lbl_clean = label.replace("\n", " ")
    LABELS_CLEAN.append(lbl_clean)
    if label not in results:
        continue
    df = results[label]["df"]
    rounds = df["round"].tolist()
    f1     = df["mean_f1"].tolist()
    std    = df["std_f1"].tolist()

    # ── F1 curves ──
    ax_f1.plot(rounds, f1, color=color, linewidth=2, label=lbl_clean)
    ax_f1.fill_between(rounds,
                        [f - s for f,s in zip(f1,std)],
                        [f + s for f,s in zip(f1,std)],
                        alpha=0.12, color=color)

    # ── Variance (std) ──
    ax_std.plot(rounds, std, color=color, linewidth=1.8, label=lbl_clean)

    # ── round time ──
    if "round_time_s" in df.columns:
        ax_rt.plot(rounds, df["round_time_s"].tolist(),
                   color=color, linewidth=1.5, label=lbl_clean, alpha=0.8)

    # ── cumulative comm ──
    if "comm_cost_mb" in df.columns:
        ax_cum.plot(rounds, df["comm_cost_mb"].tolist(),
                    color=color, linewidth=1.8, label=lbl_clean)

    # ── F1 zoom round 10–40 ──
    idx_lo = max(0, 9)
    idx_hi = min(len(rounds)-1, 39)
    ax_r10.plot(rounds[idx_lo:idx_hi+1], f1[idx_lo:idx_hi+1],
                color=color, linewidth=2, label=lbl_clean, marker="o",
                markersize=4)

# ── Final bar chart ──
bar_labels, bar_f1, bar_std, bar_colors = [], [], [], []
for label, _, _, _, color in CONFIGS:
    lbl_clean = label.replace("\n", " ")
    if label not in results:
        continue
    df = results[label]["df"]
    bar_labels.append(lbl_clean)
    bar_f1.append(df.iloc[-1]["mean_f1"])
    bar_std.append(df.iloc[-1]["std_f1"])
    bar_colors.append(color)

x_pos = range(len(bar_labels))
bars = ax_bar.bar(x_pos, bar_f1, color=bar_colors,
                  yerr=bar_std, capsize=6,
                  error_kw={"linewidth":1.5,"ecolor":"#333"})
for bar, val, std_ in zip(bars, bar_f1, bar_std):
    ax_bar.text(bar.get_x() + bar.get_width()/2,
                val + std_ + 0.015, f"{val:.3f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
ax_bar.set_xticks(x_pos)
ax_bar.set_xticklabels(bar_labels, fontsize=9)
ax_bar.set_ylim(0, 1.0)
ax_bar.axhline(0.75, color="red", linestyle="--", linewidth=1, alpha=0.6, label="Target 0.75")
ax_bar.set_title("Final F1 (round 100)", fontsize=11, fontweight="bold")
ax_bar.set_ylabel("F1-macro")
ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
ax_bar.legend(fontsize=8)

# ── Client spread (min/max per algo) ──
client_cols = [c for c in results[list(results.keys())[0]]["df"].columns
               if c.startswith("f1_client_")]
for label, _, _, _, color in CONFIGS:
    lbl_clean = label.replace("\n", " ")
    if label not in results:
        continue
    df = results[label]["df"]
    if client_cols:
        f1_min = df[client_cols].min(axis=1).tolist()
        f1_max = df[client_cols].max(axis=1).tolist()
        rounds = df["round"].tolist()
        ax_sp.plot(rounds, f1_min, color=color, linewidth=1.2,
                   linestyle="--", label=f"{lbl_clean} (min)")
        ax_sp.plot(rounds, f1_max, color=color, linewidth=1.2,
                   linestyle="-",  label=f"{lbl_clean} (max)", alpha=0.7)

# ── Formatting ──
ax_f1.set_title("F1-macro theo round (mean ± std shade)", fontsize=12, fontweight="bold")
ax_f1.set_xlabel("Round"); ax_f1.set_ylabel("F1-macro")
ax_f1.set_ylim(0, 1.0); ax_f1.grid(True, alpha=0.3)
ax_f1.axhline(0.75, color="red", linestyle="--", linewidth=1, alpha=0.5)
ax_f1.legend(fontsize=11, loc="upper left")

ax_std.set_title("Std F1 (Variance clients)", fontsize=10, fontweight="bold")
ax_std.set_xlabel("Round"); ax_std.set_ylabel("Std F1")
ax_std.grid(True, alpha=0.3); ax_std.legend(fontsize=8)

ax_r10.set_title("F1 zoom: round 10–40", fontsize=10, fontweight="bold")
ax_r10.set_xlabel("Round"); ax_r10.set_ylabel("F1-macro")
ax_r10.grid(True, alpha=0.3); ax_r10.legend(fontsize=8)

ax_sp.set_title("Client spread: min & max F1", fontsize=10, fontweight="bold")
ax_sp.set_xlabel("Round"); ax_sp.set_ylabel("F1-macro")
ax_sp.grid(True, alpha=0.3)
ax_sp.legend(fontsize=7, ncol=2)

ax_cum.set_title("Cumulative Comm Cost (MB)", fontsize=10, fontweight="bold")
ax_cum.set_xlabel("Round"); ax_cum.set_ylabel("MB")
ax_cum.grid(True, alpha=0.3); ax_cum.legend(fontsize=8)

ax_rt.set_title("Round time (s)", fontsize=10, fontweight="bold")
ax_rt.set_xlabel("Round"); ax_rt.set_ylabel("Seconds")
ax_rt.grid(True, alpha=0.3); ax_rt.legend(fontsize=8)

OUT_PNG = f"{SAVE_DIR}/alpha005_cifar_comparison.png"
plt.savefig(OUT_PNG, dpi=130, bbox_inches="tight")
print(f"[PLOT] Saved: {OUT_PNG}")

# ── Summary table ──
print("\n" + "="*65)
print(f"{'Thuật toán':<22} {'F1@r50':>8} {'F1@r100':>8} {'Std@100':>8} {'Δ(r50→r100)':>12}")
print("="*65)
for label, _, _, _, _ in CONFIGS:
    if label not in results:
        continue
    lbl_clean = label.replace("\n"," ")
    df = results[label]["df"]
    f1_50  = df[df["round"]==50]["mean_f1"].values[0] if 50 in df["round"].values else float("nan")
    f1_100 = df.iloc[-1]["mean_f1"]
    std100 = df.iloc[-1]["std_f1"]
    delta  = f1_100 - f1_50
    print(f"{lbl_clean:<22} {f1_50:>8.4f} {f1_100:>8.4f} {std100:>8.4f} {delta:>+12.4f}")
print("="*65)
print(f"\n[DONE] Kết quả: {SAVE_DIR}/alpha005_cifar_comparison.png")
