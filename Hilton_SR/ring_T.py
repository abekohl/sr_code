"""Twelve-state ring transition matrix T and analytical SR matrix (I - gamma T)^{-1}."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

N = 12
P_FORWARD = 0.8
P_BACKWARD = 0.2

T = np.zeros((N, N))
for i in range(N):
    forward = (i + 1) % N
    backward = (i - 1) % N
    T[i, forward] = P_FORWARD
    T[i, backward] = P_BACKWARD

print("Transition matrix T:")
print(np.round(T, 1))
print("\nRow sums:", T.sum(axis=1))


def simulate_trajectory(T, start_idx, n_steps, rng=None):
    rng = rng or np.random.default_rng()
    states = np.empty(n_steps + 1, dtype=int)
    states[0] = start_idx
    for t in range(n_steps):
        states[t + 1] = rng.choice(T.shape[1], p=T[states[t]])
    return states


labels = [f"L{i+1}" for i in range(N)]

fig, ax = plt.subplots(figsize=(7, 6))
gamma = 0.9
SR = np.linalg.inv(np.eye(T.shape[0]) - gamma * T)
im = ax.imshow(SR, cmap="Blues", vmin=0, vmax=SR.max())
plt.colorbar(im, ax=ax, label=r"$(I - \gamma T)^{-1}_{ij}$")

ax.set_xticks(range(N))
ax.set_xticklabels(labels, rotation=45)
ax.set_yticks(range(N))
ax.set_yticklabels(labels)
ax.set_xlabel("Successor landmark $j$")
ax.set_ylabel("Current landmark $i$")
ax.set_title(
    rf"Discounted successor representation ($\gamma={gamma}$)\n"
    r"Ring topology ($P_{\mathrm{fwd}}=0.8$, $P_{\mathrm{bwd}}=0.2$)"
)

sr_mid = 0.55 * SR.max()
for i in range(N):
    for j in range(N):
        val = SR[i, j]
        tc = "white" if val < sr_mid else "black"
        ax.text(
            j,
            i,
            f"{val:.2f}",
            ha="center",
            va="center",
            fontsize=7,
            color=tc,
            fontweight="bold",
        )

plt.tight_layout()
out_dir = Path(__file__).resolve().parent / "outputs"
out_dir.mkdir(parents=True, exist_ok=True)
sr_path = out_dir / "ring_T.png"
plt.savefig(sr_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Wrote {sr_path}")

TRAJECTORY_SEED = 222
rng = np.random.default_rng(TRAJECTORY_SEED)
n_steps = 80
start = 0
path = simulate_trajectory(T, start, n_steps, rng=rng)
label_path = " → ".join(labels[i] for i in path)
print(f"\nTrajectory ({n_steps} steps, start {labels[start]}, seed={TRAJECTORY_SEED}):")
print(label_path)

fig2, ax2 = plt.subplots(figsize=(9, 3))
ax2.plot(path, "o-", ms=3, lw=1)
ax2.set_yticks(range(N))
ax2.set_yticklabels(labels)
ax2.set_xlabel("Time step")
ax2.set_ylabel("Landmark")
ax2.set_title("Trajectory sampled from T")
ax2.grid(True, alpha=0.3)
plt.tight_layout()
traj_path = out_dir / "ring_trajectory.png"
plt.savefig(traj_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Wrote {traj_path}")
