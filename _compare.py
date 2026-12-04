import pandas as pd, os

files = {
    "Baseline b32/e5/r100" : "results/alpha005_cifar_FedProx_local_agg_result.csv",
    "v2 b64/e20/r70"       : "results/alpha005_cifar_fedprox_b64_e20_r70_result.csv",
    "v3 b128/e30/r70"      : "results/alpha005_cifar_fedprox_b128_e30_r70_result.csv",
}

def f1_at(df, r):
    row = df[df["round"] == r]
    return f"{row['mean_f1'].values[0]:.4f}" if len(row) else "  N/A"

print(f"{'Config':<24} {'F1@r10':>8} {'F1@r30':>8} {'F1@r50':>8} {'F1@last':>8} {'Std@last':>9} {'Rounds':>7}")
print("-" * 72)
for name, path in files.items():
    if not os.path.exists(path):
        print(f"{name:<24} NOT FOUND")
        continue
    df = pd.read_csv(path)
    last = df.iloc[-1]
    print(f"{name:<24} {f1_at(df,10):>8} {f1_at(df,30):>8} {f1_at(df,50):>8} "
          f"{last['mean_f1']:>8.4f} {last['std_f1']:>9.4f} {len(df):>7}")

# Chi tiết từng round của v2 và v3
print()
for name, path in list(files.items())[1:]:
    if not os.path.exists(path): continue
    df = pd.read_csv(path)
    print(f"\n--- {name} --- sample rounds ---")
    for r in [1, 5, 10, 20, 30, 40, 50, 60, 70]:
        row = df[df["round"] == r]
        if len(row):
            print(f"  r{r:3d}: F1={row['mean_f1'].values[0]:.4f}  std={row['std_f1'].values[0]:.4f}  time={row['round_time_s'].values[0]:.0f}s")
