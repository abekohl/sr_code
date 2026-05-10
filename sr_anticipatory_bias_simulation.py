from __future__ import annotations

"""SR anticipatory bias: structured = w→w+1. Default unstructured = next word uniform over
all *other* words (zero diagonal; matches the experimental random baseline). For the legacy
control (50/50 w+1 vs w+2 only) use ``--unstructured-mode two_forward``."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Model import Model
from PlaceInputs import PlaceInputs


def signed_circular_diff(a: int, b: int, mod: int) -> int:
    return int(((a - b + mod // 2) % mod) - mod // 2)


def build_structured_successors(n_words: int) -> Dict[int, Tuple[int, ...]]:
    return {w: ((w + 1) % n_words,) for w in range(n_words)}


def build_unstructured_successors_uniform_other(n_words: int) -> Dict[int, Tuple[int, ...]]:
    """Next word uniform among all others (diagonal zero); matches experimental unstructured control."""
    return {
        w: tuple(sorted(set(range(n_words)) - {w}))
        for w in range(n_words)
    }


def build_unstructured_successors_two_forward_only(n_words: int) -> Dict[int, Tuple[int, ...]]:
    """Legacy control: 50/50 between w+1 and w+2 only (still forward-biased)."""
    return {w: ((w + 1) % n_words, (w + 2) % n_words) for w in range(n_words)}


def transition_from_successors(
    n_words: int, successors: Dict[int, Tuple[int, ...]]
) -> np.ndarray:
    t = np.zeros((n_words, n_words), dtype=float)
    for s in range(n_words):
        options = successors[s]
        p = 1.0 / float(len(options))
        for nxt in options:
            t[s, int(nxt)] += p
    return t


def build_ring_transition(n_states: int, p_forward: float, p_reverse: float) -> np.ndarray:
    t = np.zeros((n_states, n_states), dtype=float)
    for s in range(n_states):
        t[s, (s + 1) % n_states] = float(p_forward)
        t[s, (s - 1) % n_states] = float(p_reverse)
    return t


def build_sparse_random_walk_transition(
    n_states: int, degree: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    neighbors: List[set[int]] = [set() for _ in range(n_states)]
    for i in range(n_states):
        j = (i + 1) % n_states
        neighbors[i].add(j)
        neighbors[j].add(i)
    while True:
        deficits = [i for i in range(n_states) if len(neighbors[i]) < degree]
        if not deficits:
            break
        a = int(deficits[int(rng.integers(0, len(deficits)))])
        candidates = [
            b
            for b in deficits
            if b != a and b not in neighbors[a] and len(neighbors[b]) < degree
        ]
        if not candidates:
            break
        b = int(candidates[int(rng.integers(0, len(candidates)))])
        neighbors[a].add(b)
        neighbors[b].add(a)

    t = np.zeros((n_states, n_states), dtype=float)
    for i in range(n_states):
        nbrs = sorted(neighbors[i])
        if not nbrs:
            t[i, i] = 1.0
            continue
        p = 1.0 / float(len(nbrs))
        for j in nbrs:
            t[i, j] = p
    return t


def sample_next_state(
    state: int, successors: Dict[int, Tuple[int, ...]], rng: np.random.Generator
) -> int:
    options = successors[state]
    if len(options) == 1:
        return int(options[0])
    return int(options[int(rng.integers(0, len(options)))])


def build_pretraining_sequence(
    n_words: int,
    n_trials: int,
    successors: Dict[int, Tuple[int, ...]],
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    seq: List[Tuple[int, int]] = []
    state = 0
    for _ in range(n_trials):
        nxt = sample_next_state(state, successors, rng)
        seq.append((state, nxt))
        state = nxt
    return seq


def empirical_transition_matrix(n_states: int, transitions: List[Tuple[int, int]]) -> np.ndarray:
    counts = np.zeros((n_states, n_states), dtype=float)
    for s, s_next in transitions:
        counts[int(s), int(s_next)] += 1.0
    row_sum = np.sum(counts, axis=1, keepdims=True)
    row_sum[row_sum == 0.0] = 1.0
    return counts / row_sum


def estimate_sr_td(
    n_states: int,
    transitions: List[Tuple[int, int]],
    gamma: float,
    lr: float,
) -> np.ndarray:
    m_hat = np.zeros((n_states, n_states), dtype=float)
    eye = np.eye(n_states, dtype=float)
    for s, s_next in transitions:
        td_target = eye[s] + gamma * m_hat[s_next]
        m_hat[s] += lr * (td_target - m_hat[s])
    return m_hat


def estimate_sr_td_with_snapshots(
    n_states: int,
    transitions: List[Tuple[int, int]],
    gamma: float,
    lr: float,
    snapshot_steps: List[int],
) -> Dict[int, np.ndarray]:
    m_hat = np.zeros((n_states, n_states), dtype=float)
    eye = np.eye(n_states, dtype=float)
    snapshots: Dict[int, np.ndarray] = {0: m_hat.copy()}
    for step, (s, s_next) in enumerate(transitions, start=1):
        td_target = eye[s] + gamma * m_hat[s_next]
        m_hat[s] += lr * (td_target - m_hat[s])
        if step in snapshot_steps:
            snapshots[step] = m_hat.copy()
    if transitions:
        snapshots[len(transitions)] = m_hat.copy()
    return snapshots


def circular_mean_sector(sectors: List[int], k_sectors: int) -> int:
    if len(sectors) == 1:
        return int(sectors[0])
    ang = 2 * np.pi * np.array(sectors, dtype=float) / float(k_sectors)
    mean_ang = np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))
    if mean_ang < 0:
        mean_ang += 2 * np.pi
    return int(np.round((mean_ang / (2 * np.pi)) * k_sectors)) % k_sectors


@dataclass
class ConditionResult:
    mean_abs_error: float
    mean_signed_error: float
    anticipatory_bias: float
    sr_matrix: np.ndarray
    transition_matrix: np.ndarray
    empirical_transition_matrix: np.ndarray
    j_gaussian: np.ndarray
    j_total: np.ndarray


def successors_for_condition(
    condition: str, n_words: int, unstructured_mode: str
) -> Dict[int, Tuple[int, ...]]:
    if condition == "structured":
        return build_structured_successors(n_words)
    if unstructured_mode == "uniform_other":
        return build_unstructured_successors_uniform_other(n_words)
    if unstructured_mode == "two_forward":
        return build_unstructured_successors_two_forward_only(n_words)
    raise ValueError(f"Unknown unstructured_mode: {unstructured_mode}")


def run_condition(
    condition: str,
    n_words: int,
    k_sectors: int,
    pretrain_trials: int,
    gamma: float,
    sr_lr: float,
    phase_order: str,
    update_recurrent_during_study: bool,
    seed: int,
    unstructured_mode: str = "uniform_other",
) -> ConditionResult:
    rng = np.random.default_rng(seed)
    successors = successors_for_condition(condition, n_words, unstructured_mode)

    transitions = build_pretraining_sequence(
        n_words=n_words,
        n_trials=pretrain_trials,
        successors=successors,
        rng=rng,
    )
    m_hat = estimate_sr_td(n_words, transitions, gamma=gamma, lr=sr_lr)
    t_true = transition_from_successors(n_words, successors)
    t_emp = empirical_transition_matrix(n_words, transitions)

    place_inputs = PlaceInputs(N_inp=n_words, num_states=n_words, decay_constant=0.25).get_inputs()

    model = Model(
        N_inp=n_words,
        N_bar=n_words,
        num_states=n_words,
        gaussian_J_ix=False,
        steps=40,
        weight_var=7.0,
    )
    j_gaussian = model.J_xx.copy()

    true_sectors = rng.integers(0, k_sectors, size=n_words)
    study_order = np.arange(n_words, dtype=int)
    j_cache = np.zeros((k_sectors, n_words), dtype=float)
    cache_counts = np.zeros(k_sectors, dtype=float)

    def run_study_with_current_jxx() -> None:
        preacts, acts, _, _ = model.run_recurrent(place_inputs, rec_strength=1.0)
        for w in study_order:
            sector = int(true_sectors[w])
            x_ss = acts[w]
            j_cache[sector] += x_ss
            cache_counts[sector] += 1.0
            if update_recurrent_during_study:
                model.update(place_inputs[w], acts[w], preacts[w])

    j_total = j_gaussian + m_hat

    if phase_order == "pretrain-study-test":
        model.J_xx = j_total
        run_study_with_current_jxx()
    elif phase_order == "study-pretrain-test":
        run_study_with_current_jxx()
        model.J_xx = j_total
    else:
        raise ValueError(f"Unknown phase order: {phase_order}")

    row_mask = cache_counts > 0
    j_cache[row_mask] /= cache_counts[row_mask, None]

    cue_order = np.array(rng.permutation(n_words), dtype=int)
    _, acts_test, _, _ = model.run_recurrent(place_inputs, rec_strength=1.0)
    per_word_error = np.full(n_words, np.nan, dtype=float)
    per_word_bias = np.full(n_words, np.nan, dtype=float)

    for w in cue_order:
        x_ss = acts_test[w]
        logits = j_cache @ x_ss
        pred_sector = int(np.argmax(logits))

        true_sector = int(true_sectors[w])
        err = signed_circular_diff(pred_sector, true_sector, k_sectors)
        per_word_error[w] = float(err)

        next_words = successors[w]
        next_sectors = [int(true_sectors[nw]) for nw in next_words]
        expected_sector = circular_mean_sector(next_sectors, k_sectors)

        toward_next = signed_circular_diff(expected_sector, true_sector, k_sectors)
        if toward_next == 0:
            per_word_bias[w] = 0.0
        else:
            per_word_bias[w] = float(np.sign(toward_next) * err)

    return ConditionResult(
        mean_abs_error=float(np.nanmean(np.abs(per_word_error))),
        mean_signed_error=float(np.nanmean(per_word_error)),
        anticipatory_bias=float(np.nanmean(per_word_bias)),
        sr_matrix=m_hat,
        transition_matrix=t_true,
        empirical_transition_matrix=t_emp,
        j_gaussian=j_gaussian,
        j_total=j_total,
    )


def sem(x: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    return float(np.std(x, ddof=1) / np.sqrt(x.size))


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def welch_pvalue_two_sided(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float("nan")
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    denom = np.sqrt(va / a.size + vb / b.size)
    if denom <= 0:
        return float("nan")
    t = (float(np.mean(a)) - float(np.mean(b))) / denom
    p = 2.0 * (1.0 - normal_cdf(abs(t)))
    return float(np.clip(p, 0.0, 1.0))


def p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def sig_label(p: float) -> str:
    stars = p_to_stars(p)
    if stars:
        return f"{stars}  p={p:.3f}"
    return f"p={p:.3f}"


def add_sig_bracket(ax, x1: float, x2: float, y: float, h: float, text: str) -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="0.2", linewidth=1.3, clip_on=False)
    ax.text((x1 + x2) / 2.0, y + h * 1.08, text, ha="center", va="bottom", fontsize=10, color="0.15")


def simulate_trajectory_from_t(
    t: np.ndarray, n_steps: int, seed: int, start_state: int = 0
) -> List[Tuple[int, int]]:
    rng = np.random.default_rng(seed)
    n_states = int(t.shape[0])
    s = int(start_state) % n_states
    traj: List[Tuple[int, int]] = []
    for _ in range(n_steps):
        probs = t[s]
        nxt = int(rng.choice(np.arange(n_states), p=probs))
        traj.append((s, nxt))
        s = nxt
    return traj


def analytical_sr_from_t(t: np.ndarray, gamma: float) -> np.ndarray:
    n = t.shape[0]
    i = np.eye(n, dtype=float)
    return np.linalg.inv(i - gamma * t)


def plot_td_vs_analytical_panels(
    snapshots: Dict[int, np.ndarray],
    analytical: np.ndarray,
    title_prefix: str,
    out_path: Path,
) -> None:
    keys = sorted(k for k in snapshots.keys() if k >= 0)
    n_panels = len(keys) + 1
    n_cols = min(3, n_panels)
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows))
    axes = np.array(axes).reshape(n_rows, n_cols)

    for idx, k in enumerate(keys):
        r = idx // n_cols
        c = idx % n_cols
        ax = axes[r, c]
        im = ax.imshow(snapshots[k], origin="lower", aspect="auto", cmap="viridis")
        ax.set_title(f"{title_prefix}\nTD SR step={k}")
        ax.set_xlabel("future state")
        ax.set_ylabel("current state")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    idx = len(keys)
    r = idx // n_cols
    c = idx % n_cols
    ax = axes[r, c]
    im = ax.imshow(analytical, origin="lower", aspect="auto", cmap="viridis")
    ax.set_title(f"{title_prefix}\nAnalytical SR")
    ax.set_xlabel("future state")
    ax.set_ylabel("current state")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for off in range(n_panels, n_rows * n_cols):
        rr = off // n_cols
        cc = off % n_cols
        axes[rr, cc].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_toy_sr_demos(
    out_dir: Path,
    gamma: float,
    sr_lr: float,
    seed: int,
    n_steps: int,
) -> Dict[str, np.ndarray]:
    n_states_ring = 20
    t_ring = build_ring_transition(n_states_ring, p_forward=0.8, p_reverse=0.2)
    traj_ring = simulate_trajectory_from_t(t_ring, n_steps=n_steps, seed=seed + 1, start_state=0)
    snaps_ring = estimate_sr_td_with_snapshots(
        n_states=n_states_ring,
        transitions=traj_ring,
        gamma=gamma,
        lr=sr_lr,
        snapshot_steps=[max(1, n_steps // 20), max(1, n_steps // 5), max(1, n_steps // 2)],
    )
    sr_ring_analytical = analytical_sr_from_t(t_ring, gamma=gamma)
    plot_td_vs_analytical_panels(
        snaps_ring,
        sr_ring_analytical,
        "Ring env (80% forward, 20% reverse)",
        out_dir / "toy_ring_sr_td_vs_analytical.png",
    )

    n_states_sparse = 24
    t_sparse = build_sparse_random_walk_transition(n_states_sparse, degree=3, seed=seed + 77)
    traj_sparse = simulate_trajectory_from_t(t_sparse, n_steps=n_steps, seed=seed + 2, start_state=0)
    snaps_sparse = estimate_sr_td_with_snapshots(
        n_states=n_states_sparse,
        transitions=traj_sparse,
        gamma=gamma,
        lr=sr_lr,
        snapshot_steps=[max(1, n_steps // 20), max(1, n_steps // 5), max(1, n_steps // 2)],
    )
    sr_sparse_analytical = analytical_sr_from_t(t_sparse, gamma=gamma)
    plot_td_vs_analytical_panels(
        snaps_sparse,
        sr_sparse_analytical,
        "Sparse random-walk env",
        out_dir / "toy_sparse_sr_td_vs_analytical.png",
    )

    return {
        "toy_ring_transition": t_ring,
        "toy_ring_sr_analytical": sr_ring_analytical,
        "toy_ring_sr_td_final": snaps_ring[max(snaps_ring.keys())],
        "toy_sparse_transition": t_sparse,
        "toy_sparse_sr_analytical": sr_sparse_analytical,
        "toy_sparse_sr_td_final": snaps_sparse[max(snaps_sparse.keys())],
    }


def plot_condition_summary(
    abs_errors: Dict[str, np.ndarray],
    biases: Dict[str, np.ndarray],
    out_dir: Path,
    *,
    footnote: str | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    conds = ["structured", "unstructured"]
    abs_err_mean = [float(np.mean(abs_errors[c])) for c in conds]
    abs_err_sem = [sem(abs_errors[c]) for c in conds]
    bias_mean = [float(np.mean(biases[c])) for c in conds]
    bias_sem = [sem(biases[c]) for c in conds]
    p_abs = welch_pvalue_two_sided(abs_errors["structured"], abs_errors["unstructured"])
    p_bias = welch_pvalue_two_sided(biases["structured"], biases["unstructured"])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    x = np.arange(len(conds))
    colors = ["#4C78A8", "#F28E7F"]
    jitter_rng = np.random.default_rng(1234)

    axes[0].bar(
        x,
        abs_err_mean,
        yerr=abs_err_sem,
        capsize=6,
        color=colors,
        edgecolor="0.25",
        linewidth=1.1,
        error_kw={"elinewidth": 2.2, "ecolor": "0.1", "capthick": 2.2},
    )
    for i, c in enumerate(conds):
        jitter = jitter_rng.uniform(-0.08, 0.08, size=abs_errors[c].size)
        axes[0].scatter(np.full(abs_errors[c].size, i) + jitter, abs_errors[c], s=12, alpha=0.25, color="0.1")
    axes[0].set_xticks(x, conds)
    axes[0].set_ylabel("Absolute recall error (sectors)")
    axes[0].set_title("Recall Error\nWithin-subject mean +/- SEM", fontsize=12)
    axes[0].axhline(0.0, color="0.45", linestyle="--", linewidth=1.5, zorder=0)
    axes[0].grid(True, axis="y", alpha=0.18, linewidth=0.8)
    y0 = max(abs_err_mean[i] + abs_err_sem[i] for i in range(2))
    add_sig_bracket(axes[0], 0, 1, y=y0 + 0.08, h=0.05, text=sig_label(p_abs))

    axes[1].bar(
        x,
        bias_mean,
        yerr=bias_sem,
        capsize=6,
        color=colors,
        edgecolor="0.25",
        linewidth=1.1,
        error_kw={"elinewidth": 2.2, "ecolor": "0.1", "capthick": 2.2},
    )
    for i, c in enumerate(conds):
        jitter = jitter_rng.uniform(-0.08, 0.08, size=biases[c].size)
        axes[1].scatter(np.full(biases[c].size, i) + jitter, biases[c], s=12, alpha=0.25, color="0.1")
    axes[1].set_xticks(x, conds)
    axes[1].axhline(0.0, color="0.2", linestyle="--", linewidth=2.0, zorder=0)
    axes[1].set_ylabel("Forward anticipatory bias (signed sectors)")
    axes[1].set_title("Forward Bias\nPositive = toward expected next item", fontsize=12)
    axes[1].grid(True, axis="y", alpha=0.18, linewidth=0.8)
    y1 = max(bias_mean[i] + bias_sem[i] for i in range(2))
    add_sig_bracket(axes[1], 0, 1, y=y1 + 0.08, h=0.05, text=sig_label(p_bias))

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="both", length=0)

    if footnote:
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        fig.text(0.5, 0.015, footnote, ha="center", fontsize=8.5, color="0.32")
    else:
        plt.tight_layout()
    plt.savefig(out_dir / "sr_anticipatory_bias_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_matrix(m: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    im = ax.imshow(m, origin="lower", aspect="auto", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("next state")
    ax.set_ylabel("current state")
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("value")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sr_matrices_side_by_side(
    m_structured: np.ndarray, m_unstructured: np.ndarray, out_path: Path
) -> None:
    vmin = float(min(np.min(m_structured), np.min(m_unstructured)))
    vmax = float(max(np.max(m_structured), np.max(m_unstructured)))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    titles = ("Structured", "Unstructured")
    for ax, mat, ttl in zip(axes, (m_structured, m_unstructured), titles):
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(f"SR matrix: {ttl}")
        ax.set_xlabel("next state")
        ax.set_ylabel("current state")
    fig.subplots_adjust(right=0.88)
    cbar = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.04)
    cbar.ax.set_ylabel("value")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_j_decomposition(
    j_gaussian: np.ndarray,
    sr_matrix: np.ndarray,
    j_total: np.ndarray,
    condition: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    mats = [
        (j_gaussian, "J_gaussian"),
        (sr_matrix, "M (TD learned SR)"),
        (j_total, "J_total = J_gaussian + M"),
    ]
    for ax, (mat, ttl) in zip(axes, mats):
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis")
        ax.set_title(ttl)
        ax.set_xlabel("to state")
        ax.set_ylabel("from state")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Recurrent weight decomposition: {condition}", y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="SR-guided anticipatory bias simulation.")
    ap.add_argument("--n-words", type=int, default=20, help="Number of words/states.")
    ap.add_argument("--k-sectors", type=int, default=24, help="Number of circle sectors for J_cache rows.")
    ap.add_argument("--pretrain-trials", type=int, default=100, help="Pretraining transition samples.")
    ap.add_argument("--gamma", type=float, default=0.9, help="SR discount factor.")
    ap.add_argument("--sr-lr", type=float, default=0.15, help="SR TD learning rate.")
    ap.add_argument(
        "--update-recurrent-during-study",
        action="store_true",
        help="Also apply Model.update at each study item (off by default).",
    )
    ap.add_argument(
        "--phase-order",
        choices=["pretrain-study-test", "study-pretrain-test"],
        default="pretrain-study-test",
        help="Choose ordering to test study/pretraining order effects.",
    )
    ap.add_argument("--seed", type=int, default=7, help="Base random seed.")
    ap.add_argument("--n-subjects", type=int, default=80, help="Number of simulated subjects per condition.")
    ap.add_argument("--td-steps", type=int, default=5000, help="TD trajectory length for toy SR demos.")
    ap.add_argument(
        "--unstructured-mode",
        choices=["uniform_other", "two_forward"],
        default="uniform_other",
        help=(
            "Unstructured pretraining: 'uniform_other' = next word uniform over all other states "
            "(experimental control; no directional bias). "
            "'two_forward' = legacy 50/50 w+1 vs w+2 only (forward-biased baseline)."
        ),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=repo / "outputs" / "sr_anticipatory_bias",
        help="Output directory for npz + png.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    toy_outputs = run_toy_sr_demos(
        out_dir=out_dir,
        gamma=float(args.gamma),
        sr_lr=float(args.sr_lr),
        seed=int(args.seed),
        n_steps=int(args.td_steps),
    )

    conds = ["structured", "unstructured"]
    abs_errors: Dict[str, np.ndarray] = {}
    signed_errors: Dict[str, np.ndarray] = {}
    biases: Dict[str, np.ndarray] = {}
    sr_mean: Dict[str, np.ndarray] = {}
    t_mean: Dict[str, np.ndarray] = {}
    t_emp_mean: Dict[str, np.ndarray] = {}
    jg_mean: Dict[str, np.ndarray] = {}
    jt_mean: Dict[str, np.ndarray] = {}

    for cond_i, cond in enumerate(conds):
        cond_results: List[ConditionResult] = []
        for subj in range(int(args.n_subjects)):
            result = run_condition(
                condition=cond,
                n_words=int(args.n_words),
                k_sectors=int(args.k_sectors),
                pretrain_trials=int(args.pretrain_trials),
                gamma=float(args.gamma),
                sr_lr=float(args.sr_lr),
                phase_order=str(args.phase_order),
                update_recurrent_during_study=bool(args.update_recurrent_during_study),
                seed=int(args.seed + 10_000 * cond_i + subj),
                unstructured_mode=str(args.unstructured_mode),
            )
            cond_results.append(result)

        abs_errors[cond] = np.array([r.mean_abs_error for r in cond_results], dtype=float)
        signed_errors[cond] = np.array([r.mean_signed_error for r in cond_results], dtype=float)
        biases[cond] = np.array([r.anticipatory_bias for r in cond_results], dtype=float)
        sr_mean[cond] = np.mean(np.stack([r.sr_matrix for r in cond_results], axis=0), axis=0)
        t_mean[cond] = np.mean(np.stack([r.transition_matrix for r in cond_results], axis=0), axis=0)
        t_emp_mean[cond] = np.mean(
            np.stack([r.empirical_transition_matrix for r in cond_results], axis=0), axis=0
        )
        jg_mean[cond] = np.mean(np.stack([r.j_gaussian for r in cond_results], axis=0), axis=0)
        jt_mean[cond] = np.mean(np.stack([r.j_total for r in cond_results], axis=0), axis=0)

    footnote = (
        "Unstructured: next word uniform over all other states (diagonal 0); matches experimental control."
        if str(args.unstructured_mode) == "uniform_other"
        else "Unstructured (legacy): 50/50 between w+1 and w+2 only (forward-biased)."
    )
    plot_condition_summary(abs_errors, biases, out_dir, footnote=footnote)
    plot_sr_matrices_side_by_side(
        sr_mean["structured"],
        sr_mean["unstructured"],
        out_dir / "sr_matrix_structured_unstructured.png",
    )
    for cond in conds:
        plot_matrix(sr_mean[cond], f"SR matrix: {cond}", out_dir / f"sr_matrix_{cond}.png")
        plot_matrix(
            t_mean[cond],
            f"Transition matrix (theoretical): {cond}",
            out_dir / f"transition_matrix_{cond}.png",
        )
        plot_matrix(
            t_emp_mean[cond],
            f"Transition matrix (empirical pretraining): {cond}",
            out_dir / f"transition_matrix_empirical_{cond}.png",
        )
        plot_j_decomposition(
            j_gaussian=jg_mean[cond],
            sr_matrix=sr_mean[cond],
            j_total=jt_mean[cond],
            condition=cond,
            out_path=out_dir / f"j_decomposition_{cond}.png",
        )

    np.savez_compressed(
        out_dir / "sr_anticipatory_bias_results.npz",
        n_words=int(args.n_words),
        k_sectors=int(args.k_sectors),
        pretrain_trials=int(args.pretrain_trials),
        n_subjects=int(args.n_subjects),
        gamma=float(args.gamma),
        sr_lr=float(args.sr_lr),
        update_recurrent_during_study=bool(args.update_recurrent_during_study),
        phase_order=str(args.phase_order),
        unstructured_mode=np.array(str(args.unstructured_mode)),
        structured_abs_errors=abs_errors["structured"],
        unstructured_abs_errors=abs_errors["unstructured"],
        structured_signed_errors=signed_errors["structured"],
        unstructured_signed_errors=signed_errors["unstructured"],
        structured_anticipatory_bias=biases["structured"],
        unstructured_anticipatory_bias=biases["unstructured"],
        structured_sr_matrix_mean=sr_mean["structured"],
        unstructured_sr_matrix_mean=sr_mean["unstructured"],
        structured_transition_matrix=t_mean["structured"],
        unstructured_transition_matrix=t_mean["unstructured"],
        structured_transition_matrix_empirical=t_emp_mean["structured"],
        unstructured_transition_matrix_empirical=t_emp_mean["unstructured"],
        structured_j_gaussian=jg_mean["structured"],
        unstructured_j_gaussian=jg_mean["unstructured"],
        structured_j_total=jt_mean["structured"],
        unstructured_j_total=jt_mean["unstructured"],
        toy_ring_transition=toy_outputs["toy_ring_transition"],
        toy_ring_sr_analytical=toy_outputs["toy_ring_sr_analytical"],
        toy_ring_sr_td_final=toy_outputs["toy_ring_sr_td_final"],
        toy_sparse_transition=toy_outputs["toy_sparse_transition"],
        toy_sparse_sr_analytical=toy_outputs["toy_sparse_sr_analytical"],
        toy_sparse_sr_td_final=toy_outputs["toy_sparse_sr_td_final"],
    )

    print("Saved:")
    print(f"  unstructured_mode={args.unstructured_mode}")
    print(f"  {out_dir / 'sr_anticipatory_bias_summary.png'}")
    print(f"  {out_dir / 'sr_anticipatory_bias_results.npz'}")
    print(f"  {out_dir / 'toy_ring_sr_td_vs_analytical.png'}")
    print(f"  {out_dir / 'toy_sparse_sr_td_vs_analytical.png'}")
    print(f"  {out_dir / 'j_decomposition_structured.png'}")
    print(f"  {out_dir / 'j_decomposition_unstructured.png'}")
    print(f"  {out_dir / 'sr_matrix_structured_unstructured.png'}")
    for cond in conds:
        print(
            f"{cond:12s} abs_error={np.mean(abs_errors[cond]):.3f}+/-{sem(abs_errors[cond]):.3f}  "
            f"signed_error={np.mean(signed_errors[cond]):.3f}+/-{sem(signed_errors[cond]):.3f}  "
            f"anticipatory_bias={np.mean(biases[cond]):.3f}+/-{sem(biases[cond]):.3f}"
        )


if __name__ == "__main__":
    main()
