"""
Terminal 2: Chỉ chạy FedProx
  CIFAR-10 · alpha=0.05 · scale_free · 100 rounds
"""

import os, sys, time
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from main import make_cfg, run_single

SAVE_DIR = "./results"
os.makedirs(SAVE_DIR, exist_ok=True)

label     = "FedProx\n(local+agg)"
algo_safe = "FedProx_local_agg"
csv_path  = f"{SAVE_DIR}/alpha005_cifar_{algo_safe}_result.csv"
ckpt_path = f"{SAVE_DIR}/checkpoints/alpha005_cifar_{algo_safe}_ckpt.pt"
os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

if os.path.exists(csv_path):
    print(f"[SKIP] FedProx — CSV đã có: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Rounds: {len(df)}  |  Final F1={df.iloc[-1]['mean_f1']:.4f}")
    sys.exit(0)

print("="*60)
print("  FedProx | CIFAR-10 | alpha=0.05 | 100 rounds")
print("="*60)

cfg = make_cfg(
    algorithm    = "fedprox",
    mu           = 0.1,
    mu_local     = 0.1,
    mu_agg       = 0.1,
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
    ckpt_path    = ckpt_path,
    fresh        = False,
)

t0 = time.time()
tracker = run_single(cfg)
elapsed = time.time() - t0

df = tracker.to_dataframe()
df.to_csv(csv_path, index=False)

print(f"\n[DONE] FedProx | {elapsed/60:.1f} min")
print(f"  F1@50  = {df[df['round']==50]['mean_f1'].values[0]:.4f}")
print(f"  F1@100 = {df.iloc[-1]['mean_f1']:.4f}")
print(f"  Std@100= {df.iloc[-1]['std_f1']:.4f}")
print(f"  Saved : {csv_path}")

if os.path.exists(ckpt_path):
    os.remove(ckpt_path)
