#!/usr/bin/env python3
"""Reads results.csv, prints tables, draws the 3 required plots.
Usage: python3 analyze.py [results.csv] [fixed_P]     (default fixed_P = 4)
"""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV     = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
FIXED_P = int(sys.argv[2]) if len(sys.argv) > 2 else 4

df = pd.read_csv(CSV)

# ---- 1. correctness: every run's mass vs the sequential mass ----
seq_mass = df[df.impl == "seq"].groupby(["N", "T"]).mass.first().rename("seq_mass")
chk = df.join(seq_mass, on=["N", "T"])
chk["rel_diff"] = (chk.mass - chk.seq_mass).abs() / chk.seq_mass
print("=== Correctness (max relative difference vs sequential) ===")
print(chk.groupby(["impl", "N", "T"]).rel_diff.max().unstack(["N", "T"]).to_string())
print(f"Overall max relative difference: {chk.rel_diff.max():.3e}  (limit 1e-5)\n")

# ---- 2. averages, speedup, efficiency ----
# trimmed mean: drop the fastest and the slowest run, average the rest
def trimmed_mean(x):
    x = sorted(x)
    return sum(x[1:-1]) / (len(x) - 2) if len(x) >= 3 else sum(x) / len(x)

g = df.groupby(["impl", "N", "T", "P"]).time.agg(
        ["mean", "std", "count", "min", "max", trimmed_mean]).reset_index()
g = g.rename(columns={"mean": "raw_mean"}).rename(columns={"trimmed_mean": "mean"})
t_seq = g[g.impl == "seq"].set_index(["N", "T"])["mean"].rename("t_seq")
g = g.join(t_seq, on=["N", "T"])
g["speedup"]    = g.t_seq / g["mean"]
g["efficiency"] = g.speedup / g.P
g.to_csv("summary.csv", index=False, float_format="%.6f")

print("=== Average execution time [s] (trimmed mean: min and max run dropped) ===")
for impl in ["seq", "mpi", "pthread"]:
    sub = g[g.impl == impl].pivot_table(index=["N", "T"], columns="P", values="mean")
    print(f"\n{impl}:\n{sub.round(4).to_string()}")
print("\n=== Speedup S(P) = T_seq / T(P) ===")
for impl in ["mpi", "pthread"]:
    sub = g[g.impl == impl].pivot_table(index=["N", "T"], columns="P", values="speedup")
    print(f"\n{impl}:\n{sub.round(2).to_string()}")
print("\n=== Efficiency E(P) = S(P) / P ===")
for impl in ["mpi", "pthread"]:
    sub = g[g.impl == impl].pivot_table(index=["N", "T"], columns="P", values="efficiency")
    print(f"\n{impl}:\n{sub.round(2).to_string()}")

Ns = sorted(df.N.unique())
Ts = sorted(df["T"].unique())
Ps = sorted(df[df.impl != "seq"].P.unique())
names = {"seq": "Sequential", "mpi": "MPI", "pthread": "Pthreads"}

# ---- 3a. execution time vs N (fixed P) ----
fig, axes = plt.subplots(1, len(Ts), figsize=(6 * len(Ts), 4.5), squeeze=False)
for ax, T in zip(axes[0], Ts):
    for impl, mk in [("seq", "o"), ("mpi", "s"), ("pthread", "^")]:
        P = 1 if impl == "seq" else FIXED_P
        sub = g[(g.impl == impl) & (g["T"] == T) & (g.P == P)].sort_values("N")
        label = names[impl] if impl == "seq" else f"{names[impl]} (P={P})"
        ax.plot(sub.N, sub["mean"], marker=mk, label=label)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(Ns); ax.set_xticklabels(Ns)
    ax.set_xlabel("Grid size N"); ax.set_ylabel("Execution time [s]")
    ax.set_title(f"Execution time vs N  (T = {T})")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig("plot_time_vs_N.png", dpi=150)

# ---- 3b / 3c. speedup and efficiency vs P ----
def plot_metric(metric, fname, ylabel, ideal):
    fig, axes = plt.subplots(len(Ts), 2, figsize=(12, 4.5 * len(Ts)), squeeze=False)
    for row, T in enumerate(Ts):
        for col, impl in enumerate(["mpi", "pthread"]):
            ax = axes[row][col]
            for N in Ns:
                sub = g[(g.impl == impl) & (g.N == N) & (g["T"] == T)].sort_values("P")
                ax.plot(sub.P, sub[metric], marker="o", label=f"N = {N}")
            ax.plot(Ps, [ideal(p) for p in Ps], "k--", label="Ideal")
            ax.set_xscale("log", base=2); ax.set_xticks(Ps); ax.set_xticklabels(Ps)
            ax.set_xlabel("Processes / threads (P)"); ax.set_ylabel(ylabel)
            ax.set_title(f"{names[impl]}: {ylabel}  (T = {T})")
            ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(fname, dpi=150)

plot_metric("speedup",    "plot_speedup.png",    "Speedup S(P)",    lambda p: p)
plot_metric("efficiency", "plot_efficiency.png", "Efficiency E(P)", lambda p: 1.0)

print("\nSaved: summary.csv, plot_time_vs_N.png, plot_speedup.png, plot_efficiency.png")
