"""
FedProx v2: batch=64, local_epochs=20, rounds=70
CIFAR-10 · alpha=0.05 · scale_free · FedProx mu=0.1
"""
import os, sys, time
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from main import make_cfg, run_single

SAVE_DIR = "./results"
os.makedirs(SAVE_DIR, exist_ok=True)

VARIANT   = "fedprox_b64_e20"
CSV_PATH  = f"{SAVE_DIR}/alpha005_cifar_{VARIANT}_result.csv"
CKPT_PATH = f"{SAVE_DIR}/checkpoints/alpha005_cifar_{VARIANT}_ckpt.pt"
os.makedirs(os.path.dirname(CKPT_PATH), exist_ok=True)

if os.path.exists(CSV_PATH):
    print(f"[SKIP] {VARIANT} — CSV đã có")
    df = pd.read_csv(CSV_PATH)
    print(f"  F1={df.iloc[-1]['mean_f1']:.4f}  Std={df.iloc[-1]['std_f1']:.4f}")
    sys.exit(0)

print("="*62)
print(f"  FedProx | batch=64 | local_epochs=20 | rounds=100")
print(f"  CIFAR-10 · alpha=0.05 · scale_free · mu=0.1")
print("="*62)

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
    local_epochs = 20,
    eval_every   = 1,
    batch_size   = 64,
    lr           = 0.01,
    size_mode    = "default",
    ckpt_path    = CKPT_PATH,
    fresh        = False,
)

t0 = time.time()
tracker = run_single(cfg)
elapsed = time.time() - t0

df = tracker.to_dataframe()
df.to_csv(CSV_PATH, index=False)

if os.path.exists(CKPT_PATH):
    os.remove(CKPT_PATH)

print(f"\n[DONE] {elapsed/60:.1f} min")
print(f"  F1  = {df.iloc[-1]['mean_f1']:.4f}")
print(f"  Std = {df.iloc[-1]['std_f1']:.4f}")
print(f"  CSV = {CSV_PATH}")

# So sánh nhanh với baseline
base = f"{SAVE_DIR}/alpha005_cifar_FedProx_local_agg_result.csv"
if os.path.exists(base):
    df_base = pd.read_csv(base)
    f1_base = df_base.iloc[-1]["mean_f1"]
    f1_new  = df.iloc[-1]["mean_f1"]
    print(f"\n  Baseline (b32/e5/r100):  F1={f1_base:.4f}")
    print(f"  v2      (b64/e20/r70):   F1={f1_new:.4f}  Δ={f1_new-f1_base:+.4f}")
