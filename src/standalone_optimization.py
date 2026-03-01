# standalone_optimization.py
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   STANDALONE OPTIMIZATION ENGINE — BREAST CANCER DATASET                   ║
║   3 Modules | Pure NumPy / SciPy / Sklearn | Windows Safe | Python 3.14    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  MODULE 1 — GRADIENT DESCENT & VARIANTS                                     ║
║    Logistic regression trained from scratch in pure NumPy                   ║
║    Optimizers: SGD · Momentum · AdaGrad · RMSprop · Adam                   ║
║    Outputs : loss curves, accuracy curves, weight norms, convergence bar    ║
║                                                                              ║
║  MODULE 2 — CONVEX OPTIMIZATION SOLVERS                                     ║
║    LP  (scipy.linprog / HiGHS)  — Optimal decision-threshold policy        ║
║    QP  (scipy.minimize / SLSQP) — Soft-margin SVM dual                     ║
║    Outputs : LP policy heatmap, QP support-vector scatter, cost comparison  ║
║                                                                              ║
║  MODULE 3 — DEEP Q-NETWORK (DQN)                                            ║
║    Pure-NumPy 3-layer neural network  +  Adam weight updates               ║
║    ε-greedy exploration  |  Experience Replay  |  Target Network            ║
║    Clinical asymmetric reward  (FN penalty 5× FP)                          ║
║    Outputs : reward curve, Q-value landscape, policy vs threshold table     ║
║                                                                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  INSTALL (run once):                                                         ║
║      C:\\Python314\\python.exe -m pip install scikit-learn matplotlib         ║
║          seaborn numpy pandas scipy                                          ║
║                                                                              ║
║  USAGE:                                                                      ║
║      cd C:\\Users\\ether\\ml-small-dataset                                    ║
║      C:\\Python314\\python.exe src/standalone_optimization.py                 ║
║          --data data/Breast_Cancer_clean.csv                                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import warnings
import argparse
import copy
from collections import deque

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition   import PCA
from sklearn.metrics         import (
    accuracy_score, f1_score, confusion_matrix,
    precision_score, recall_score,
)
from scipy.optimize          import linprog, minimize

warnings.filterwarnings("ignore")

# ── CONFIG ────────────────────────────────────────────────────────────────────
SEED = 42
rng  = np.random.default_rng(SEED)
np.random.seed(SEED)

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "advanced_results")
os.makedirs(OUTDIR, exist_ok=True)

# Dark theme for all figures
plt.rcParams.update({
    "figure.facecolor": "#0d1117", "axes.facecolor":  "#161b22",
    "axes.edgecolor":   "#374151", "axes.labelcolor": "#9ca3af",
    "xtick.color":      "#9ca3af", "ytick.color":     "#9ca3af",
    "grid.color":       "#374151", "text.color":      "#e5e7eb",
    "legend.facecolor": "#1f2937", "legend.edgecolor":"#374151",
    "legend.labelcolor":"#e5e7eb",
})


# ══════════════════════════════════════════════════════════════════════════════
#  SHARED DATA LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_data(data_path):
    """
    Load clean CSV, stratified 80/20 split, StandardScale.
    Returns: X_train_sc, X_test_sc, y_train, y_test, n_features
    """
    if not os.path.exists(data_path):
        sys.exit(f"\n[ERROR] File not found: {data_path}\n"
                 "Run prepare_data.py first to generate the _clean.csv\n")

    df = pd.read_csv(data_path).dropna()
    if df.shape[1] < 2:
        sys.exit("[ERROR] Dataset must have at least 2 columns.")

    X = df.iloc[:, :-1].values.astype(np.float64)
    y = df.iloc[:,  -1].values
    if y.dtype == object or str(y.dtype).startswith("object"):
        y = LabelEncoder().fit_transform(y)
    y = y.astype(np.int32)

    # Binary check
    classes = np.unique(y)
    if len(classes) != 2:
        # Binarise: class with highest count = 0, other = 1
        counts = np.bincount(y)
        majority = int(np.argmax(counts))
        y = (y != majority).astype(np.int32)

    print(f"\n  Dataset : {os.path.basename(data_path)}")
    print(f"  Samples : {len(y)}   Features: {X.shape[1]}")
    print(f"  Classes : {dict(zip(*np.unique(y, return_counts=True)))}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    sc   = StandardScaler()
    Xtr  = sc.fit_transform(X_tr)
    Xte  = sc.transform(X_te)
    return Xtr, Xte, y_tr.astype(np.float64), y_te.astype(np.float64), X.shape[1]


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 1 — GRADIENT DESCENT & VARIANTS
#
#  SCIENTIFIC BACKGROUND:
#  All gradient-based optimizers solve the same problem:
#       min_{w} L(w)  where  L = −[y log σ(Xw) + (1−y) log(1−σ(Xw))]
#
#  The difference lies entirely in *how* the gradient is used to update w:
#
#  SGD (Vanilla):
#      w ← w − α ∇L       α = fixed learning rate
#      Limitation: same α for all parameters; sensitive to curvature differences
#
#  SGD + Momentum:
#      v ← β·v + ∇L        (exponential moving average of gradients)
#      w ← w − α·v
#      Intuition: accumulate velocity in consistent gradient directions,
#      dampen oscillations in high-curvature directions (like a ball rolling)
#
#  AdaGrad (Duchi et al., 2011):
#      G ← G + ∇L ⊙ ∇L    (accumulated squared gradients)
#      w ← w − α / (√G + ε) ⊙ ∇L
#      Intuition: large-gradient features get small effective α (slow down);
#      sparse/rare features get large effective α (speed up).
#      Limitation: G grows monotonically → α → 0 and learning stops.
#
#  RMSprop (Hinton, 2012):
#      v ← ρ·v + (1−ρ)·∇L⊙∇L   (exponential moving average of squared grads)
#      w ← w − α / (√v + ε) ⊙ ∇L
#      Fix for AdaGrad: v decays, so α never goes to zero.
#
#  Adam (Kingma & Ba, 2015):
#      m ← β₁·m + (1−β₁)·∇L           (1st moment = EMA of gradients)
#      v ← β₂·v + (1−β₂)·∇L⊙∇L       (2nd moment = EMA of squared grads)
#      m̂ = m/(1−β₁ᵗ)                   (bias correction)
#      v̂ = v/(1−β₂ᵗ)                   (bias correction)
#      w ← w − α·m̂/(√v̂ + ε)
#      Combines Momentum (1st moment) + RMSprop (2nd moment) + bias correction.
#      Default: β₁=0.9, β₂=0.999, ε=1e-8 — works out-of-the-box on most tasks.
# ══════════════════════════════════════════════════════════════════════════════

def _sigmoid(z):
    """Numerically stable sigmoid — avoids overflow for |z| > 500."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez       = np.exp(z[neg])
    out[neg] = ez / (1.0 + ez)
    return out


def _bce_loss_and_grad(w, b, X, y, l2=1e-4):
    """
    Binary cross-entropy loss + gradient w.r.t. (w, b).
    L2 regularisation on w only (not bias).
    Returns: scalar loss, grad_w (n_features,), scalar grad_b
    """
    n  = float(len(y))
    z  = X @ w + b                          # (n,)
    p  = _sigmoid(z)                         # (n,)
    p  = np.clip(p, 1e-9, 1.0 - 1e-9)
    L  = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    L  += 0.5 * l2 * float(w @ w)           # L2 penalty
    err = p - y                              # (n,)
    gw  = X.T @ err / n + l2 * w
    gb  = float(err.mean())
    return float(L), gw, gb


def run_gradient_descent(X_train, y_train, X_test, y_test):
    """
    Train 5 logistic regression models from scratch on breast cancer data,
    one per optimizer.  Returns history dict with loss/accuracy per epoch.
    """
    print("─"*60)
    print("  MODULE 1 → Gradient Descent & Variants")
    print("─"*60)

    N, D     = X_train.shape
    EPOCHS   = 300
    BATCH    = 64
    LR       = 0.02        # base learning rate (same for all)
    L2       = 1e-4        # L2 regularisation
    N_STEPS_PER_EPOCH = max(1, N // BATCH)

    # Optimizer definitions: (name, colour, update_fn_factory)
    def make_sgd(lr):
        def update(gw, gb, w, b, state, t):
            return w - lr * gw, b - lr * gb, state
        return update

    def make_momentum(lr, beta=0.9):
        def update(gw, gb, w, b, state, t):
            state["vw"] = beta * state["vw"] + gw
            state["vb"] = beta * state["vb"] + gb
            return w - lr * state["vw"], b - lr * state["vb"], state
        return update

    def make_adagrad(lr, eps=1e-8):
        def update(gw, gb, w, b, state, t):
            state["Gw"] += gw * gw
            state["Gb"] += gb * gb
            w_new = w - lr * gw / (np.sqrt(state["Gw"]) + eps)
            b_new = b - lr * gb / (np.sqrt(state["Gb"]) + eps)
            return w_new, b_new, state
        return update

    def make_rmsprop(lr, rho=0.9, eps=1e-8):
        def update(gw, gb, w, b, state, t):
            state["vw"] = rho * state["vw"] + (1 - rho) * gw * gw
            state["vb"] = rho * state["vb"] + (1 - rho) * gb * gb
            w_new = w - lr * gw / (np.sqrt(state["vw"]) + eps)
            b_new = b - lr * gb / (np.sqrt(state["vb"]) + eps)
            return w_new, b_new, state
        return update

    def make_adam(lr, b1=0.9, b2=0.999, eps=1e-8):
        def update(gw, gb, w, b, state, t):
            state["mw"] = b1 * state["mw"] + (1 - b1) * gw
            state["mb"] = b1 * state["mb"] + (1 - b1) * gb
            state["vw"] = b2 * state["vw"] + (1 - b2) * gw * gw
            state["vb"] = b2 * state["vb"] + (1 - b2) * gb * gb
            mw_h = state["mw"] / (1.0 - b1 ** t)
            mb_h = state["mb"] / (1.0 - b1 ** t)
            vw_h = state["vw"] / (1.0 - b2 ** t)
            vb_h = state["vb"] / (1.0 - b2 ** t)
            w_new = w - lr * mw_h / (np.sqrt(vw_h) + eps)
            b_new = b - lr * mb_h / (np.sqrt(vb_h) + eps)
            return w_new, b_new, state
        return update

    optimizers = {
        "SGD":       (make_sgd(LR),       "#60A5FA"),
        "Momentum":  (make_momentum(LR),  "#F59E0B"),
        "AdaGrad":   (make_adagrad(LR),   "#34D399"),
        "RMSprop":   (make_rmsprop(LR),   "#A78BFA"),
        "Adam":      (make_adam(LR),      "#EF4444"),
    }

    histories = {}
    idx_all   = np.arange(N)

    for opt_name, (update_fn, _) in optimizers.items():
        w     = np.zeros(D, dtype=np.float64)
        b     = 0.0
        state = {
            "vw": np.zeros(D), "vb": 0.0,
            "mw": np.zeros(D), "mb": 0.0,
            "Gw": np.zeros(D), "Gb": 0.0,
        }
        loss_hist   = []
        acc_hist    = []
        wnorm_hist  = []
        gnorm_hist  = []
        t           = 0   # global step counter for bias correction

        for epoch in range(EPOCHS):
            # Shuffle mini-batches
            perm = np.random.permutation(N)
            for step in range(N_STEPS_PER_EPOCH):
                batch_idx = perm[step * BATCH : (step + 1) * BATCH]
                Xb, yb    = X_train[batch_idx], y_train[batch_idx]
                _, gw, gb = _bce_loss_and_grad(w, b, Xb, yb, L2)
                t        += 1
                w, b, state = update_fn(gw, gb, w, b, state, t)

            # Epoch-level metrics (full training set)
            L, gw_full, _ = _bce_loss_and_grad(w, b, X_train, y_train, L2)
            p_pred         = (_sigmoid(X_train @ w + b) >= 0.5).astype(int)
            acc            = float(accuracy_score(y_train.astype(int), p_pred))
            loss_hist.append(L)
            acc_hist.append(acc)
            wnorm_hist.append(float(np.linalg.norm(w)))
            gnorm_hist.append(float(np.linalg.norm(gw_full)))

        # Final test accuracy
        p_test  = (_sigmoid(X_test @ w + b) >= 0.5).astype(int)
        test_acc = float(accuracy_score(y_test.astype(int), p_test))
        test_f1  = float(f1_score(y_test.astype(int), p_test, zero_division=0))

        # Convergence speed = first epoch where loss < 10% above final loss
        final_loss    = loss_hist[-1]
        threshold_loss = final_loss * 1.10
        conv_epoch = next(
            (i for i, l in enumerate(loss_hist) if l <= threshold_loss), EPOCHS-1
        )

        histories[opt_name] = {
            "loss":      loss_hist,
            "acc":       acc_hist,
            "wnorm":     wnorm_hist,
            "gnorm":     gnorm_hist,
            "test_acc":  test_acc,
            "test_f1":   test_f1,
            "conv_ep":   conv_epoch,
            "w":         w.copy(),
            "b":         b,
            "y_pred":    p_test,
        }
        print(f"  ✓  {opt_name:<12}  TestAcc={test_acc*100:.2f}%  "
              f"F1={test_f1:.4f}  Converged@ep={conv_epoch}")

    return histories


def plot_gd_results(histories, y_test, n_features):
    """4-panel figure: loss curves, accuracy, weight norms, convergence bar."""
    opts   = list(histories.keys())
    colors = ["#60A5FA", "#F59E0B", "#34D399", "#A78BFA", "#EF4444"]
    epochs = range(1, len(histories[opts[0]]["loss"]) + 1)

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(
        "Gradient Descent Variants — Logistic Regression from Scratch\n"
        "SGD | Momentum | AdaGrad | RMSprop | Adam  —  Breast Cancer Dataset",
        fontsize=14, fontweight="bold", color="white", y=0.98
    )
    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        hspace=0.52, wspace=0.30,
        top=0.92, bottom=0.06, left=0.07, right=0.97
    )

    # ── Panel (0,0): Training Loss curves ─────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    for name, col in zip(opts, colors):
        ax0.plot(epochs, histories[name]["loss"], color=col, lw=2, label=name)
    ax0.set_title("Training Loss (Binary Cross-Entropy + L2)\n"
                  "Lower faster = better optimizer",
                  fontsize=10, fontweight="bold", color="white")
    ax0.set_xlabel("Epoch"); ax0.set_ylabel("Loss")
    ax0.legend(fontsize=9); ax0.grid(alpha=0.25, linestyle="--")

    # ── Panel (0,1): Training Accuracy curves ─────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    for name, col in zip(opts, colors):
        ax1.plot(epochs, [a*100 for a in histories[name]["acc"]],
                 color=col, lw=2, label=name)
    ax1.set_title("Training Accuracy per Epoch\n"
                  "Plateau = converged",
                  fontsize=10, fontweight="bold", color="white")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy (%)")
    ax1.legend(fontsize=9); ax1.grid(alpha=0.25, linestyle="--")

    # ── Panel (1,0): Weight Norm evolution ────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    for name, col in zip(opts, colors):
        ax2.plot(epochs, histories[name]["wnorm"], color=col, lw=2, label=name)
    ax2.set_title("||w|| Weight Norm per Epoch\n"
                  "Diverging norm = unstable optimizer or LR too high",
                  fontsize=10, fontweight="bold", color="white")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("L2 Norm of Weights")
    ax2.legend(fontsize=9); ax2.grid(alpha=0.25, linestyle="--")

    # ── Panel (1,1): Gradient Norm evolution ──────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    for name, col in zip(opts, colors):
        ax3.plot(epochs, histories[name]["gnorm"], color=col, lw=2, label=name)
    ax3.set_title("||∇L|| Gradient Norm per Epoch\n"
                  "→ 0 = converged  |  Flat plateau = vanishing gradient",
                  fontsize=10, fontweight="bold", color="white")
    ax3.set_xlabel("Epoch"); ax3.set_ylabel("L2 Norm of Gradient")
    ax3.legend(fontsize=9); ax3.grid(alpha=0.25, linestyle="--")

    # ── Panel (2,0): Final Test Accuracy + F1 bar chart ───────────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    x      = np.arange(len(opts))
    w      = 0.35
    accs   = [histories[n]["test_acc"] * 100 for n in opts]
    f1s    = [histories[n]["test_f1"]  * 100 for n in opts]
    bars_a = ax4.bar(x - w/2, accs, w, color=colors, alpha=0.85,
                     label="Test Accuracy (%)", edgecolor="none")
    bars_f = ax4.bar(x + w/2, f1s,  w, color=colors, alpha=0.50,
                     label="Test F1 (%)",       edgecolor="none", hatch="//")
    for bar, val in list(zip(bars_a, accs)) + list(zip(bars_f, f1s)):
        ax4.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.3,
                 f"{val:.1f}", ha="center", va="bottom",
                 fontsize=8, color="white", fontweight="bold")
    ax4.set_xticks(x); ax4.set_xticklabels(opts, fontsize=9)
    ax4.set_title("Final Test Performance\n"
                  "Solid = Accuracy  |  Hatched = F1 Score",
                  fontsize=10, fontweight="bold", color="white")
    ax4.set_ylabel("Score (%)"); ax4.set_ylim(50, 100)
    ax4.legend(fontsize=8); ax4.grid(axis="y", alpha=0.25, linestyle="--")

    # ── Panel (2,1): Convergence speed ────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 1])
    conv_eps = [histories[n]["conv_ep"] for n in opts]
    bars_c = ax5.bar(opts, conv_eps, color=colors, alpha=0.85, edgecolor="none")
    for bar, val in zip(bars_c, conv_eps):
        ax5.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1,
                 str(val), ha="center", va="bottom",
                 fontsize=9, color="white", fontweight="bold")
    ax5.set_title("Convergence Speed (epochs to reach 90% of final loss)\n"
                  "Fewer epochs = faster convergence",
                  fontsize=10, fontweight="bold", color="white")
    ax5.set_ylabel("Epochs to Converge")
    ax5.grid(axis="y", alpha=0.25, linestyle="--")

    path = os.path.join(OUTDIR, "module1_gradient_descent.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  [SAVED] → {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 2 — CONVEX OPTIMIZATION SOLVERS (LP + QP)
#
#  SCIENTIFIC BACKGROUND:
#
#  LINEAR PROGRAMMING (LP):
#  A LP is: min c^T x  subject to  Ax ≤ b, x ≥ 0
#  Every LP with a bounded feasible region has a global optimum at a vertex
#  of the feasible polytope (simplex theorem).  No local minima exist.
#  Solver: HiGHS (state-of-the-art interior-point + simplex, scipy 1.7+)
#
#  APPLICATION — Optimal Decision Policy:
#  The model outputs a probability p ∈ [0,1] per patient.  We discretise
#  into N=20 bins.  For each bin we choose d[i] ∈ [0,1] (relaxed binary):
#    d[i]=1 → classify bin i as "Deceased"
#    d[i]=0 → classify bin i as "Alive"
#  Objective (linear): minimise total clinical cost
#    = FP_cost · Σ(n_alive[i] · d[i]) + FN_cost · Σ(n_dead[i] · (1−d[i]))
#    = Σ[(FP_cost·n_alive[i] − FN_cost·n_dead[i]) · d[i]] + constant
#  Constraint (linear): must catch ≥ 50% of deceased patients
#    Σ(n_dead[i] · d[i]) ≥ 0.5 · total_dead
#  Bounds: 0 ≤ d[i] ≤ 1
#  The LP solution reveals the optimal cost-weighted threshold policy.
#
#  QUADRATIC PROGRAMMING (QP) — Soft-Margin SVM Dual:
#  Hard-margin SVM primal: min_{w,b} 0.5||w||² s.t. y_i(w·x_i + b) ≥ 1
#  Its Lagrangian dual (Wolfe dual) is:
#    max_α  Σα_i − 0.5 ΣΣ α_i α_j y_i y_j (x_i · x_j)
#    s.t.   0 ≤ α_i ≤ C  (box constraint)
#           Σ α_i y_i = 0  (equality constraint)
#  This is a convex QP — guaranteed single global optimum.
#  We solve it with scipy SLSQP (Sequential Least-Squares Programming).
#  KKT conditions: points where α_i > 0 are SUPPORT VECTORS — the only
#  training points that define the decision hyperplane.
# ══════════════════════════════════════════════════════════════════════════════

def run_lp_solver(X_test, y_test, y_prob):
    """
    Solve LP to find the optimal per-bin decision policy that minimises
    total clinical cost subject to a minimum recall constraint.
    Returns: lp_policy (array of 0/1 per bin), bin details, result
    """
    N_BINS    = 20
    FP_COST   = 1.0   # cost of false positive (unnecessary treatment)
    FN_COST   = 5.0   # cost of false negative (missed cancer — 5× worse)

    bin_edges        = np.linspace(0.0, 1.0, N_BINS + 1)
    n_alive_per_bin  = np.zeros(N_BINS, dtype=np.float64)
    n_dead_per_bin   = np.zeros(N_BINS, dtype=np.float64)

    for i in range(N_BINS):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        # Include upper edge only for last bin
        if i < N_BINS - 1:
            mask = (y_prob >= lo) & (y_prob < hi)
        else:
            mask = (y_prob >= lo) & (y_prob <= hi)
        n_alive_per_bin[i] = float((y_test[mask] == 0).sum())
        n_dead_per_bin[i]  = float((y_test[mask] == 1).sum())

    total_dead  = n_dead_per_bin.sum()
    total_alive = n_alive_per_bin.sum()

    # LP objective: c[i] = FP_COST*n_alive[i] - FN_COST*n_dead[i]
    # (constant FN_COST*total_dead absorbed — doesn't affect optimum)
    c_lp     = FP_COST * n_alive_per_bin - FN_COST * n_dead_per_bin
    bounds   = [(0.0, 1.0)] * N_BINS

    # Constraint: Σ n_dead[i] * d[i] >= 0.5 * total_dead
    # → -Σ n_dead[i] * d[i] <= -0.5 * total_dead
    A_ub = -n_dead_per_bin.reshape(1, N_BINS)
    b_ub = np.array([-0.5 * total_dead])

    result = linprog(
        c_lp, A_ub=A_ub, b_ub=b_ub,
        bounds=bounds, method="highs"
    )

    lp_policy  = (result.x > 0.5).astype(int)
    bin_centres = np.array([
        float((bin_edges[i] + bin_edges[i+1]) / 2) for i in range(N_BINS)
    ])

    return {
        "lp_policy":       lp_policy,
        "bin_centres":     bin_centres,
        "n_alive":         n_alive_per_bin,
        "n_dead":          n_dead_per_bin,
        "lp_solution":     result.x,
        "lp_cost":         float(result.fun),
        "lp_success":      result.success,
        "FP_COST":         FP_COST,
        "FN_COST":         FN_COST,
        "total_dead":      total_dead,
        "total_alive":     total_alive,
    }


def run_qp_svm(X_train, y_train):
    """
    Solve soft-margin SVM dual as a QP using scipy SLSQP.
    Uses a random subset of 250 training samples for tractability.
    Returns: alpha, support_vector_mask, QP result
    """
    N_SUB = min(250, len(y_train))
    idx   = rng.choice(len(y_train), size=N_SUB, replace=False)
    X_sub = X_train[idx].astype(np.float64)
    y_sub = y_train[idx].astype(np.float64)
    # Convert labels to {-1, +1} for SVM convention
    y_svm = np.where(y_sub == 0, -1.0, 1.0)

    C = 1.0  # soft-margin penalty

    # Linear kernel: K_ij = yi*yj*(xi·xj)  + small diagonal for stability
    K = np.outer(y_svm, y_svm) * (X_sub @ X_sub.T)
    K += 1e-8 * np.eye(N_SUB)

    def dual_obj(alpha):
        return 0.5 * float(alpha @ K @ alpha) - float(alpha.sum())

    def dual_grad(alpha):
        return (K @ alpha - np.ones(N_SUB)).astype(np.float64)

    constraints = {
        "type": "eq",
        "fun":  lambda a: float(a @ y_svm),
        "jac":  lambda a: y_svm.copy(),
    }
    bounds = [(0.0, C)] * N_SUB

    result_qp = minimize(
        fun=dual_obj,
        x0=np.zeros(N_SUB),
        jac=dual_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-8, "disp": False},
    )

    alpha = result_qp.x
    sv_mask = alpha > 1e-4   # support vectors: α > 0 (KKT condition)

    # Recover weight vector w = Σ α_i y_i x_i
    w_svm = (alpha * y_svm) @ X_sub    # (n_features,)

    # Recover bias b: average over support vectors
    sv_idx = np.where(sv_mask)[0]
    if len(sv_idx) > 0:
        margins = y_svm[sv_idx] * (X_sub[sv_idx] @ w_svm)
        b_svm   = float(np.mean(y_svm[sv_idx] - X_sub[sv_idx] @ w_svm))
    else:
        b_svm = 0.0

    return {
        "alpha":     alpha,
        "sv_mask":   sv_mask,
        "X_sub":     X_sub,
        "y_svm":     y_svm,
        "w_svm":     w_svm,
        "b_svm":     b_svm,
        "n_sv":      int(sv_mask.sum()),
        "qp_obj":    float(result_qp.fun),
        "qp_success":result_qp.success,
        "result":    result_qp,
    }


def _apply_policy(y_test, y_prob, bin_centres, lp_policy, N_BINS=20):
    """Convert LP bin policy to per-sample predictions."""
    bin_edges = np.linspace(0.0, 1.0, N_BINS + 1)
    y_pred    = np.zeros(len(y_test), dtype=int)
    for i in range(N_BINS):
        lo, hi = bin_edges[i], bin_edges[i+1]
        if i < N_BINS - 1:
            mask = (y_prob >= lo) & (y_prob < hi)
        else:
            mask = (y_prob >= lo) & (y_prob <= hi)
        y_pred[mask] = int(lp_policy[i])
    return y_pred


def plot_convex_results(lp_data, qp_data, y_test, y_prob):
    """4-panel figure: LP policy + cost, QP support vectors + convergence."""
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "Convex Optimization Solvers — Breast Cancer Dataset\n"
        "Left: Linear Program (Optimal Decision Policy)  |  "
        "Right: Quadratic Program (Soft-Margin SVM Dual)",
        fontsize=14, fontweight="bold", color="white", y=0.98
    )
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        hspace=0.48, wspace=0.30,
        top=0.91, bottom=0.07, left=0.07, right=0.97
    )

    bc    = lp_data["bin_centres"]
    N_BINS = len(bc)

    # ── Panel (0,0): LP — Per-bin decision policy ──────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    bar_colors = ["#EF4444" if p == 1 else "#3B82F6"
                  for p in lp_data["lp_policy"]]
    ax0.bar(bc, lp_data["n_alive"] + lp_data["n_dead"],
            width=1.0/N_BINS, color="#374151", alpha=0.4,
            label="All patients in bin", edgecolor="none")
    ax0.bar(bc, lp_data["n_dead"],
            width=1.0/N_BINS, color="#EF4444", alpha=0.7,
            label="Deceased patients",   edgecolor="none")
    for i, (b, p) in enumerate(zip(bc, lp_data["lp_policy"])):
        ax0.axvspan(b - 1.0/(2*N_BINS), b + 1.0/(2*N_BINS),
                    ymin=0.85, ymax=1.0,
                    color="#EF4444" if p == 1 else "#3B82F6", alpha=0.80)
    # LP boundary line (first bin classified as Deceased)
    boundary_bins = [bc[i] for i in range(N_BINS) if lp_data["lp_policy"][i] == 1]
    if boundary_bins:
        lp_boundary = min(boundary_bins)
        ax0.axvline(lp_boundary, color="#F59E0B", lw=2.5, linestyle="--",
                    label=f"LP boundary ≈ {lp_boundary:.2f}")
    ax0.axvline(0.5, color="#6b7280", lw=1.5, linestyle=":",
                label="Fixed threshold 0.50")
    ax0.set_title(
        f"LP Optimal Decision Policy\n"
        f"Red bar-top = classify as Deceased | Blue = classify as Alive\n"
        f"Cost ratio FN/FP = {lp_data['FN_COST']:.0f}  "
        f"{'[Converged]' if lp_data['lp_success'] else '[NOT converged]'}",
        fontsize=9, fontweight="bold", color="white"
    )
    ax0.set_xlabel("Predicted Probability")
    ax0.set_ylabel("Patient Count")
    ax0.legend(fontsize=8)
    ax0.grid(alpha=0.2, linestyle="--")

    # ── Panel (1,0): LP — Clinical cost comparison ────────────────────────────
    ax1 = fig.add_subplot(gs[1, 0])
    policies = {
        "LP Optimal":   lp_data["lp_policy"],
        "Thresh=0.30":  (bc >= 0.30).astype(int),
        "Thresh=0.40":  (bc >= 0.40).astype(int),
        "Thresh=0.50":  (bc >= 0.50).astype(int),
    }
    policy_colors = ["#EF4444", "#F59E0B", "#A78BFA", "#60A5FA"]
    policy_metrics = {}

    for pol_name, pol in policies.items():
        y_pred_pol  = _apply_policy(y_test, y_prob, bc, pol)
        y_te_i      = y_test.astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te_i, y_pred_pol).ravel()
        cost   = lp_data["FP_COST"] * fp + lp_data["FN_COST"] * fn
        recall = float(tp) / (float(tp) + float(fn) + 1e-9)
        f1     = float(f1_score(y_te_i, y_pred_pol, zero_division=0))
        policy_metrics[pol_name] = {
            "cost": cost, "recall": recall, "f1": f1, "fn": fn, "fp": fp
        }

    pol_names  = list(policy_metrics.keys())
    costs      = [policy_metrics[n]["cost"]   for n in pol_names]
    recalls    = [policy_metrics[n]["recall"] * 100 for n in pol_names]

    x  = np.arange(len(pol_names))
    w  = 0.35
    b1 = ax1.bar(x - w/2, costs,   w, color=policy_colors, alpha=0.85,
                 label="Clinical Cost (↓)", edgecolor="none")
    ax1b = ax1.twinx()
    ax1b.set_facecolor("#161b22")
    b2 = ax1b.bar(x + w/2, recalls, w, color=policy_colors, alpha=0.45,
                  label="Recall % (↑)", edgecolor="none", hatch="//")
    for bar, val in zip(b1, costs):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + max(costs)*0.01,
                 f"{val:.0f}", ha="center", va="bottom",
                 fontsize=9, color="white", fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(pol_names, fontsize=8.5)
    ax1.set_ylabel("Total Clinical Cost  (lower = better)", color="#EF4444")
    ax1b.set_ylabel("Recall of Deceased (%)  (higher = better)",
                    color="#60A5FA")
    ax1b.tick_params(colors="#9ca3af")
    ax1.set_title(
        "LP Policy vs Fixed Thresholds — Clinical Cost Trade-off\n"
        "Solid = Cost | Hatched = Recall  "
        "(LP finds minimum cost meeting recall constraint)",
        fontsize=9, fontweight="bold", color="white"
    )
    ax1.grid(axis="y", alpha=0.2, linestyle="--")

    # ── Panel (0,1): QP — Support Vectors in PCA space ───────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    X_sub = qp_data["X_sub"]
    y_svm = qp_data["y_svm"]
    sv    = qp_data["sv_mask"]

    pca2  = PCA(n_components=2, random_state=SEED)
    X_2d  = pca2.fit_transform(X_sub)
    var_e = pca2.explained_variance_ratio_

    # Non-support vectors
    ax2.scatter(X_2d[~sv & (y_svm == -1), 0], X_2d[~sv & (y_svm == -1), 1],
                c="#3B82F6", s=18, alpha=0.45, edgecolors="none",
                label="Alive (non-SV)")
    ax2.scatter(X_2d[~sv & (y_svm ==  1), 0], X_2d[~sv & (y_svm ==  1), 1],
                c="#EF4444", s=18, alpha=0.45, edgecolors="none",
                label="Deceased (non-SV)")
    # Support vectors (ringed)
    ax2.scatter(X_2d[sv  & (y_svm == -1), 0], X_2d[sv  & (y_svm == -1), 1],
                c="#3B82F6", s=90, alpha=0.9,  edgecolors="white", lw=1.5,
                label=f"Alive SV (n={int((sv & (y_svm==-1)).sum())})", zorder=5)
    ax2.scatter(X_2d[sv  & (y_svm ==  1), 0], X_2d[sv  & (y_svm ==  1), 1],
                c="#EF4444", s=90, alpha=0.9,  edgecolors="white", lw=1.5,
                label=f"Deceased SV (n={int((sv & (y_svm==1)).sum())})", zorder=5)

    ax2.set_title(
        f"QP/SVM Support Vectors (PCA 2D)\n"
        f"{qp_data['n_sv']}/{len(y_svm)} support vectors  |  "
        f"PC1={var_e[0]*100:.1f}%  PC2={var_e[1]*100:.1f}% variance\n"
        f"QP dual objective = {qp_data['qp_obj']:.4f}  "
        f"{'[Converged]' if qp_data['qp_success'] else '[NOT converged]'}",
        fontsize=9, fontweight="bold", color="white"
    )
    ax2.set_xlabel(f"PC1 ({var_e[0]*100:.1f}% var)")
    ax2.set_ylabel(f"PC2 ({var_e[1]*100:.1f}% var)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.2, linestyle="--")

    # ── Panel (1,1): QP — Alpha distribution (support vector weights) ─────────
    ax3 = fig.add_subplot(gs[1, 1])
    alpha = qp_data["alpha"]
    sv    = qp_data["sv_mask"]

    # Bar: alpha values for support vectors only
    sv_indices = np.where(sv)[0]
    sv_alphas  = alpha[sv_indices]
    sv_labels  = qp_data["y_svm"][sv_indices]
    sv_colors  = ["#EF4444" if l == 1 else "#3B82F6" for l in sv_labels]

    sort_order = np.argsort(sv_alphas)[::-1]
    top_n = min(40, len(sv_alphas))
    ax3.bar(range(top_n),
            sv_alphas[sort_order[:top_n]],
            color=[sv_colors[i] for i in sort_order[:top_n]],
            width=0.8, edgecolor="none", alpha=0.85)
    ax3.axhline(1e-4, color="#F59E0B", lw=1.5, linestyle="--",
                label="SV threshold (α > 1e-4)")
    ax3.set_title(
        f"Dual Variable α Distribution — Top {top_n} Support Vectors\n"
        "Red = Deceased class  |  Blue = Alive class  |  "
        "α ≈ C = on margin boundary",
        fontsize=9, fontweight="bold", color="white"
    )
    ax3.set_xlabel("Support Vector (ranked by α, largest first)")
    ax3.set_ylabel("Dual Variable α_i")
    ax3.legend(fontsize=9)
    ax3.grid(axis="y", alpha=0.2, linestyle="--")

    path = os.path.join(OUTDIR, "module2_convex_solvers.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  [SAVED] → {path}")

    # Print policy comparison table
    print(f"\n  {'Policy':<16} {'Cost':>8} {'Recall%':>9} {'F1':>8} "
          f"{'FN (missed)':>13} {'FP (false alarm)':>17}")
    print("  " + "-"*74)
    for n in pol_names:
        m = policy_metrics[n]
        print(f"  {n:<16} {m['cost']:>8.1f} {m['recall']*100:>9.1f}% "
              f"{m['f1']:>8.4f} {m['fn']:>13} {m['fp']:>17}")


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 3 — DEEP Q-NETWORK (DQN)
#
#  SCIENTIFIC BACKGROUND:
#  Q-Learning (Watkins, 1989) estimates Q*(s,a): the optimal expected
#  cumulative reward for taking action a in state s and following the
#  optimal policy thereafter.  Bellman optimality equation:
#
#    Q*(s,a) = E[r + γ max_{a'} Q*(s', a')]
#
#  DQN (Mnih et al., 2015 — DeepMind / Nature) approximates Q* with a
#  deep neural network.  Key innovations over tabular Q-learning:
#
#  1. FUNCTION APPROXIMATION: Q is parameterised by θ (neural weights).
#     This allows generalisation across similar states — a patient with
#     slightly different features shares Q-value estimates with similar
#     patients.  Tabular Q-learning cannot generalise at all.
#
#  2. EXPERIENCE REPLAY (Lin, 1992): Transitions (s,a,r,s') are stored
#     in a circular replay buffer.  Mini-batches are sampled uniformly
#     for training.  This breaks temporal correlations between consecutive
#     transitions (which would violate the i.i.d. assumption of SGD) and
#     improves data efficiency by replaying rare events multiple times.
#
#  3. TARGET NETWORK: A copy of the Q-network (θ⁻) is frozen for K steps.
#     The training target is:
#       y = r + γ max_{a'} Q(s', a'; θ⁻)
#     Without this, the moving target causes instability (chasing a
#     moving target is harder than a fixed one).
#
#  4. LOSS FUNCTION: Huber loss (smooth L1) instead of pure MSE.
#     Huber is quadratic near 0, linear for large errors → less sensitive
#     to outliers (patients with extreme rewards).
#
#  OUR ENVIRONMENT (Clinical Patient Triage):
#  State  : patient's full feature vector (15 scaled features)
#  Action : {0: Discharge (predict Alive), 1: Refer (predict Deceased)}
#  Reward : asymmetric clinical reward
#             TP (+5): correctly referred deceased → treatment benefit
#             TN (+2): correctly discharged alive  → resource saving
#             FP (−1): unnecessary referral         → manageable cost
#             FN (−5): missed deceased patient      → SEVERE clinical harm
#  γ = 0  (bandit / single-step): each patient is an independent episode.
#  This is intentional — classification decisions are independent across
#  patients.  The DQN learns a non-linear scoring function directly in
#  the raw feature space, discovering complex interaction effects that
#  a single threshold cannot capture.
# ══════════════════════════════════════════════════════════════════════════════

class ReplayBuffer:
    """Circular experience replay buffer with uniform sampling."""
    def __init__(self, maxlen=3000):
        self.buf = deque(maxlen=maxlen)

    def push(self, state, action, reward):
        """Store a transition. state: (D,) array, action: int, reward: float."""
        self.buf.append((
            state.astype(np.float32).copy(),
            int(action),
            float(reward),
        ))

    def sample(self, batch_size):
        """Return (states, actions, rewards) as numpy arrays."""
        idx       = rng.choice(len(self.buf), size=batch_size, replace=False)
        batch     = [self.buf[i] for i in idx]
        states    = np.array([b[0] for b in batch], dtype=np.float32)
        actions   = np.array([b[1] for b in batch], dtype=np.int32)
        rewards   = np.array([b[2] for b in batch], dtype=np.float32)
        return states, actions, rewards

    def __len__(self):
        return len(self.buf)


class DQNNetwork:
    """
    3-layer feed-forward neural network implemented in pure NumPy.
    Architecture: D → 32 → 16 → 2
    Activation: ReLU (hidden), Linear (output)
    Optimizer: Adam with gradient clipping
    """

    def __init__(self, input_dim, hidden1=32, hidden2=16, output_dim=2,
                 lr=5e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.lr  = float(lr)
        self.b1  = float(b1)
        self.b2  = float(b2)
        self.eps = float(eps)
        self.t   = 0   # Adam step counter

        # Xavier-He initialisation
        def init_w(fan_in, fan_out):
            return (rng.standard_normal((fan_in, fan_out)) *
                    np.sqrt(2.0 / fan_in)).astype(np.float64)

        self.W1 = init_w(input_dim, hidden1)
        self.b1_w = np.zeros(hidden1, dtype=np.float64)
        self.W2 = init_w(hidden1, hidden2)
        self.b2_w = np.zeros(hidden2, dtype=np.float64)
        self.W3 = init_w(hidden2, output_dim)
        self.b3_w = np.zeros(output_dim, dtype=np.float64)

        # Adam moment buffers
        self._init_adam()

    def _init_adam(self):
        def mk(arr):
            return np.zeros_like(arr, dtype=np.float64)
        self.mW1 = mk(self.W1); self.vW1 = mk(self.W1)
        self.mb1 = mk(self.b1_w); self.vb1 = mk(self.b1_w)
        self.mW2 = mk(self.W2); self.vW2 = mk(self.W2)
        self.mb2 = mk(self.b2_w); self.vb2 = mk(self.b2_w)
        self.mW3 = mk(self.W3); self.vW3 = mk(self.W3)
        self.mb3 = mk(self.b3_w); self.vb3 = mk(self.b3_w)

    def forward(self, X):
        """
        Forward pass.
        X : (batch, input_dim) float64
        Returns Q: (batch, 2), also caches intermediates for backward.
        """
        X = X.astype(np.float64)
        self._z1 = X  @ self.W1 + self.b1_w
        self._a1 = np.maximum(0.0, self._z1)
        self._z2 = self._a1 @ self.W2 + self.b2_w
        self._a2 = np.maximum(0.0, self._z2)
        self._z3 = self._a2 @ self.W3 + self.b3_w
        return self._z3   # linear output = Q-values

    def _adam_step(self, param, grad, m, v):
        """One Adam update. Returns (new_param, new_m, new_v)."""
        m_new = self.b1 * m + (1.0 - self.b1) * grad
        v_new = self.b2 * v + (1.0 - self.b2) * grad * grad
        m_hat = m_new / (1.0 - self.b1 ** self.t)
        v_hat = v_new / (1.0 - self.b2 ** self.t)
        param_new = param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return param_new, m_new, v_new

    def backward(self, X, Q_target):
        """
        Backward pass with Adam update.
        X        : (batch, D)
        Q_target : (batch, 2)  — target Q-values (non-taken actions = same as forward)
        Returns Huber loss (scalar).
        """
        X        = X.astype(np.float64)
        Q_target = Q_target.astype(np.float64)

        Q_pred = self.forward(X)   # re-use cached activations
        B      = float(X.shape[0])

        # Huber loss gradient
        diff   = Q_pred - Q_target
        # Huber: quadratic for |diff|<1, linear outside
        huber_grad = np.where(np.abs(diff) <= 1.0, diff, np.sign(diff)) / B
        loss   = np.mean(np.where(
            np.abs(diff) <= 1.0,
            0.5 * diff * diff,
            np.abs(diff) - 0.5
        ))

        # Backprop layer 3
        dz3 = huber_grad                        # (B, 2)
        dW3 = self._a2.T @ dz3                  # (16, 2)
        db3 = dz3.sum(axis=0)                   # (2,)

        # Backprop layer 2
        da2 = dz3 @ self.W3.T                   # (B, 16)
        dz2 = da2 * (self._z2 > 0).astype(np.float64)  # ReLU grad
        dW2 = self._a1.T @ dz2                  # (32, 16)
        db2 = dz2.sum(axis=0)                   # (16,)

        # Backprop layer 1
        da1 = dz2 @ self.W2.T                   # (B, 32)
        dz1 = da1 * (self._z1 > 0).astype(np.float64)
        dW1 = X.T   @ dz1                       # (D, 32)
        db1 = dz1.sum(axis=0)                   # (32,)

        # Gradient clipping (max norm = 1.0)
        for g in [dW1, db1, dW2, db2, dW3, db3]:
            norm = np.linalg.norm(g)
            if norm > 1.0:
                g *= 1.0 / norm

        # Adam updates
        self.t += 1
        self.W1,  self.mW1, self.vW1 = self._adam_step(self.W1,  dW1, self.mW1, self.vW1)
        self.b1_w,self.mb1, self.vb1 = self._adam_step(self.b1_w,db1, self.mb1, self.vb1)
        self.W2,  self.mW2, self.vW2 = self._adam_step(self.W2,  dW2, self.mW2, self.vW2)
        self.b2_w,self.mb2, self.vb2 = self._adam_step(self.b2_w,db2, self.mb2, self.vb2)
        self.W3,  self.mW3, self.vW3 = self._adam_step(self.W3,  dW3, self.mW3, self.vW3)
        self.b3_w,self.mb3, self.vb3 = self._adam_step(self.b3_w,db3, self.mb3, self.vb3)

        return float(loss)

    def get_weights(self):
        """Return a deep copy of all weights for target network sync."""
        return {
            "W1": self.W1.copy(), "b1": self.b1_w.copy(),
            "W2": self.W2.copy(), "b2": self.b2_w.copy(),
            "W3": self.W3.copy(), "b3": self.b3_w.copy(),
        }

    def set_weights(self, weights):
        """Load weights (used to sync target network)."""
        self.W1   = weights["W1"].copy(); self.b1_w = weights["b1"].copy()
        self.W2   = weights["W2"].copy(); self.b2_w = weights["b2"].copy()
        self.W3   = weights["W3"].copy(); self.b3_w = weights["b3"].copy()

    def predict(self, X):
        """Return Q-values without caching (inference mode)."""
        X  = X.astype(np.float64)
        a1 = np.maximum(0.0, X  @ self.W1 + self.b1_w)
        a2 = np.maximum(0.0, a1 @ self.W2 + self.b2_w)
        return a2 @ self.W3 + self.b3_w   # (n, 2)


def run_dqn(X_train, y_train, X_test, y_test):
    """
    Train a DQN clinical triage agent.
    Environment: each patient in X_train is an independent episode (γ=0).
    Evaluation: apply learned policy on X_test.
    Returns: reward history, Q-value history, final evaluation metrics.
    """
    print("─"*60)
    print("  MODULE 3 → Deep Q-Network (DQN) — Clinical Triage Agent")
    print("─"*60)

    D = X_train.shape[1]

    # ── Clinical reward table ──────────────────────────────────────────────────
    REWARD = {
        (1, 1):  5.0,   # TP: predicted Deceased, true Deceased
        (0, 0):  2.0,   # TN: predicted Alive,    true Alive
        (1, 0): -1.0,   # FP: predicted Deceased, true Alive
        (0, 1): -5.0,   # FN: predicted Alive,    true Deceased
    }

    # ── Hyperparameters ────────────────────────────────────────────────────────
    TOTAL_STEPS    = 8000    # total environment interactions
    BATCH_SIZE     = 64
    REPLAY_START   = 200     # start training after this many steps
    TARGET_UPDATE  = 100     # sync target network every N steps
    EPS_START      = 1.0
    EPS_END        = 0.05
    EPS_DECAY_RATE = (EPS_START - EPS_END) / (TOTAL_STEPS * 0.80)

    # ── Initialise networks + buffer ──────────────────────────────────────────
    q_net     = DQNNetwork(input_dim=D)
    tgt_net   = DQNNetwork(input_dim=D)
    tgt_net.set_weights(q_net.get_weights())

    buffer    = ReplayBuffer(maxlen=3000)

    # ── Training loop ─────────────────────────────────────────────────────────
    reward_hist  = []
    loss_hist    = []
    eps          = EPS_START
    n_train      = len(y_train)

    ep_reward    = 0.0
    ep_rewards_smoothed = []

    print(f"  Total steps={TOTAL_STEPS}  Batch={BATCH_SIZE}  "
          f"EpsStart={EPS_START} → EpsEnd={EPS_END}")

    for step in range(1, TOTAL_STEPS + 1):
        # Sample a random patient from training set
        idx   = int(rng.integers(0, n_train))
        state = X_train[idx].astype(np.float32)
        true_label = int(y_train[idx])

        # ε-greedy action selection
        if rng.random() < eps:
            action = int(rng.integers(0, 2))   # explore
        else:
            q_vals = q_net.predict(state.reshape(1, -1))
            action = int(np.argmax(q_vals[0]))  # exploit

        # Compute clinical reward
        reward = REWARD[(action, true_label)]
        ep_reward += reward

        # Store transition in replay buffer
        buffer.push(state, action, reward)

        # Update ε
        eps = max(EPS_END, eps - EPS_DECAY_RATE)

        # Train Q-network if buffer has enough samples
        if len(buffer) >= REPLAY_START:
            states_b, actions_b, rewards_b = buffer.sample(BATCH_SIZE)

            # Forward pass on Q-network
            Q_current = q_net.forward(states_b.astype(np.float64))  # (B, 2)

            # Target: since γ=0, target = immediate reward only
            Q_target  = Q_current.copy()    # initialise targets = current Q
            Q_target[np.arange(BATCH_SIZE), actions_b] = rewards_b.astype(np.float64)

            loss = q_net.backward(states_b.astype(np.float64), Q_target)
            loss_hist.append(loss)

        # Sync target network
        if step % TARGET_UPDATE == 0:
            tgt_net.set_weights(q_net.get_weights())

        # Log episode reward every 100 steps
        if step % 100 == 0:
            ep_rewards_smoothed.append(ep_reward / 100.0)
            reward_hist.append(ep_reward / 100.0)
            ep_reward = 0.0
            if step % 1000 == 0:
                avg_loss = float(np.mean(loss_hist[-100:])) if loss_hist else 0.0
                print(f"    Step {step:>5}/{TOTAL_STEPS}  "
                      f"ε={eps:.3f}  AvgReward={ep_rewards_smoothed[-1]:.3f}  "
                      f"Loss={avg_loss:.4f}")

    # ── Evaluate on test set ──────────────────────────────────────────────────
    Q_test    = q_net.predict(X_test.astype(np.float64))   # (n_test, 2)
    y_pred_dqn = np.argmax(Q_test, axis=1).astype(int)
    y_te_i     = y_test.astype(int)

    tn, fp, fn, tp = confusion_matrix(y_te_i, y_pred_dqn).ravel()
    acc   = float(accuracy_score(y_te_i, y_pred_dqn))
    f1    = float(f1_score(y_te_i, y_pred_dqn, zero_division=0))
    fnr   = float(fn) / (float(fn) + float(tp) + 1e-9)
    fpr   = float(fp) / (float(fp) + float(tn) + 1e-9)
    cost  = 5.0 * fn + 1.0 * fp

    print(f"\n  DQN Test Results:")
    print(f"    Accuracy = {acc*100:.2f}%   F1 = {f1:.4f}")
    print(f"    FNR (miss rate) = {fnr:.4f}   FPR = {fpr:.4f}")
    print(f"    Clinical Cost   = {cost:.0f}  (FN×5 + FP×1)")

    return {
        "reward_hist":    reward_hist,
        "loss_hist":      loss_hist,
        "q_net":          q_net,
        "y_pred_dqn":     y_pred_dqn,
        "acc":   acc, "f1": f1, "fnr": fnr, "fpr": fpr,
        "cost":  cost, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "Q_test": Q_test,
    }


def plot_dqn_results(dqn_data, y_test, X_test):
    """4-panel figure: reward curve, Q-landscape, policy distribution, scorecard."""
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "Deep Q-Network (DQN) — Clinical Triage Agent\n"
        "Pure NumPy Neural Network  |  Experience Replay  |  "
        "Target Network  |  Asymmetric Clinical Reward",
        fontsize=14, fontweight="bold", color="white", y=0.98
    )
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        hspace=0.48, wspace=0.30,
        top=0.91, bottom=0.07, left=0.07, right=0.97
    )

    # ── Panel (0,0): Reward curve ──────────────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    rh  = dqn_data["reward_hist"]
    xs  = np.arange(1, len(rh) + 1) * 100
    ax0.plot(xs, rh, color="#60A5FA", lw=1.5, alpha=0.50, label="Raw (per 100 steps)")
    if len(rh) >= 5:
        smooth_w = max(3, len(rh) // 8)
        smooth   = np.convolve(rh, np.ones(smooth_w)/smooth_w, mode="valid")
        xs_sm    = xs[smooth_w-1:]
        ax0.plot(xs_sm, smooth, color="#EF4444", lw=2.5, label=f"Smoothed (w={smooth_w})")
    ax0.axhline(0, color="#6b7280", lw=1, linestyle="--")
    ax0.set_title("DQN Training — Average Reward per 100 Steps\n"
                  "Rising trend = agent is learning  |  Plateau = converged",
                  fontsize=10, fontweight="bold", color="white")
    ax0.set_xlabel("Training Step")
    ax0.set_ylabel("Average Reward")
    ax0.legend(fontsize=9)
    ax0.grid(alpha=0.25, linestyle="--")

    # ── Panel (0,1): Q-value landscape ────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    Q_test    = dqn_data["Q_test"]   # (n_test, 2)
    q_alive   = Q_test[:, 0]
    q_deceased= Q_test[:, 1]
    q_margin  = q_deceased - q_alive   # positive = agent prefers Deceased

    # Use PCA to project test patients to 2D for visualisation
    pca_dqn = PCA(n_components=2, random_state=SEED)
    X_2d_dqn = pca_dqn.fit_transform(X_test)
    var_dqn  = pca_dqn.explained_variance_ratio_

    sc = ax1.scatter(
        X_2d_dqn[:, 0], X_2d_dqn[:, 1],
        c=q_margin, cmap="RdBu_r",
        s=18, alpha=0.75, edgecolors="none",
        vmin=-np.percentile(np.abs(q_margin), 95),
        vmax= np.percentile(np.abs(q_margin), 95),
    )
    cbar = fig.colorbar(sc, ax=ax1, fraction=0.03, pad=0.01)
    cbar.set_label("Q(Deceased) − Q(Alive)\n(positive = prefer Deceased)", 
                   color="#9ca3af", fontsize=8)
    cbar.ax.yaxis.set_tick_params(color="#9ca3af")
    ax1.set_title(f"Q-Value Landscape (PCA 2D)\n"
                  f"Red = agent strongly prefers 'Deceased'  |  "
                  f"Blue = strongly prefers 'Alive'\n"
                  f"PC1={var_dqn[0]*100:.1f}%  PC2={var_dqn[1]*100:.1f}% variance",
                  fontsize=9.5, fontweight="bold", color="white")
    ax1.set_xlabel(f"PC1 ({var_dqn[0]*100:.1f}% var)")
    ax1.set_ylabel(f"PC2 ({var_dqn[1]*100:.1f}% var)")
    ax1.grid(alpha=0.2, linestyle="--")

    # ── Panel (1,0): Predicted probability vs Q-margin scatter ────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    y_te_i = y_test.astype(int)
    alive_mask  = y_te_i == 0
    dead_mask   = y_te_i == 1

    ax2.scatter(Q_test[alive_mask, 0], Q_test[alive_mask, 1],
                c="#3B82F6", s=16, alpha=0.55, edgecolors="none",
                label=f"True Alive (n={alive_mask.sum()})")
    ax2.scatter(Q_test[dead_mask, 0], Q_test[dead_mask, 1],
                c="#EF4444", s=16, alpha=0.55, edgecolors="none",
                label=f"True Deceased (n={dead_mask.sum()})")
    ax2.plot(
        [Q_test.min(), Q_test.max()],
        [Q_test.min(), Q_test.max()],
        "w--", lw=1.5, alpha=0.5, label="Q0 = Q1 (decision boundary)"
    )
    ax2.set_title("Q-Value Scatter: Q(Alive) vs Q(Deceased)\n"
                  "Points above diagonal → predicted Deceased  |  "
                  "Below → predicted Alive",
                  fontsize=9.5, fontweight="bold", color="white")
    ax2.set_xlabel("Q-value for action = Alive")
    ax2.set_ylabel("Q-value for action = Deceased")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.2, linestyle="--")

    # ── Panel (1,1): Clinical scorecard — DQN vs RF (0.5 threshold) ──────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")

    row_labels = [
        "True Positives (TP)",
        "True Negatives (TN)",
        "False Positives (FP)",
        "False Negatives (FN) ⚠",
        "─────────────────",
        "Accuracy",
        "F1-Score",
        "FNR (Miss Rate) ↓",
        "FPR (False Alarm) ↓",
        "Clinical Cost ↓",
    ]
    dqn_vals = [
        str(dqn_data["tp"]),
        str(dqn_data["tn"]),
        str(dqn_data["fp"]),
        str(dqn_data["fn"]),
        "─────────",
        f"{dqn_data['acc']*100:.2f}%",
        f"{dqn_data['f1']:.4f}",
        f"{dqn_data['fnr']:.4f}",
        f"{dqn_data['fpr']:.4f}",
        f"{dqn_data['cost']:.0f}",
    ]

    table_data = [[r, v] for r, v in zip(row_labels, dqn_vals)]
    table = ax3.table(
        cellText=table_data,
        colLabels=["Metric", "DQN Agent"],
        cellLoc="center", loc="center",
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    for (r, c), cell in table.get_celld().items():
        cell.set_facecolor("#1f2937")
        cell.set_edgecolor("#374151")
        cell.set_text_props(color="white")
        if r == 0:
            cell.set_facecolor("#1B3A6B")
            cell.set_text_props(color="white", fontweight="bold")
        if r > 0 and r <= len(row_labels):
            label = row_labels[r - 1]
            if "FN" in label or "FNR" in label:
                cell.set_facecolor("#450a0a")
            elif "FP" in label or "FPR" in label:
                cell.set_facecolor("#312e11")

    ax3.set_title("DQN Clinical Scorecard\n"
                  "FN (missed deceased) = highest clinical risk",
                  fontsize=10, fontweight="bold", color="white", pad=12)

    path = os.path.join(OUTDIR, "module3_dqn_agent.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  [SAVED] → {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Standalone Optimization Engine — GD, LP/QP, DQN",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Outputs (saved to advanced_results/):
    module1_gradient_descent.png  — GD variants convergence
    module2_convex_solvers.png    — LP optimal policy + QP SVM
    module3_dqn_agent.png         — DQN training + Q-value landscape
        """
    )
    parser.add_argument(
        "--data", type=str, required=True,
        help="Path to clean CSV  (last column = target)\n"
             "Example: data/Breast_Cancer_clean.csv"
    )
    args = parser.parse_args()

    print("\n" + "╔" + "═"*58 + "╗")
    print("║   STANDALONE OPTIMIZATION ENGINE                         ║")
    print("║   Module 1: Gradient Descent Variants (5 optimizers)     ║")
    print("║   Module 2: Convex Solvers (LP + QP/SVM)                 ║")
    print("║   Module 3: Deep Q-Network (DQN, pure NumPy)             ║")
    print("╚" + "═"*58 + "╝\n")

    # ── Load data once — shared by all modules ────────────────────────────────
    Xtr, Xte, ytr, yte, n_features = load_data(args.data)

    print("\n" + "═"*60)
    print("  MODULE 1: Gradient Descent & Variants")
    print("═"*60)
    gd_hist = run_gradient_descent(Xtr, ytr, Xte, yte)
    plot_gd_results(gd_hist, yte, n_features)

    print("\n" + "═"*60)
    print("  MODULE 2: Convex Optimization Solvers")
    print("═"*60)
    # Use logistic regression probabilities for LP threshold optimisation
    from sklearn.linear_model import LogisticRegression as _LR
    lr_tmp = _LR(max_iter=1000, random_state=SEED, solver="lbfgs")
    lr_tmp.fit(Xtr, ytr.astype(int))
    y_prob_tmp = lr_tmp.predict_proba(Xte)[:, 1]

    lp_data  = run_lp_solver(Xte, yte, y_prob_tmp)
    qp_data  = run_qp_svm(Xtr, ytr)
    print(f"\n  LP  — Converged: {lp_data['lp_success']}  "
          f"| Total clinical cost = {lp_data['lp_cost']:.2f}")
    print(f"  QP  — Converged: {qp_data['qp_success']}  "
          f"| Support vectors: {qp_data['n_sv']}/{250}  "
          f"| Dual objective = {qp_data['qp_obj']:.4f}")
    plot_convex_results(lp_data, qp_data, yte, y_prob_tmp)

    print("\n" + "═"*60)
    print("  MODULE 3: Deep Q-Network (DQN)")
    print("═"*60)
    dqn_data = run_dqn(Xtr, ytr, Xte, yte)
    plot_dqn_results(dqn_data, yte, Xte)

    print("\n" + "╔" + "═"*58 + "╗")
    print("║   ALL 3 MODULES COMPLETE                                 ║")
    print("║   Check: advanced_results/                               ║")
    print("╠" + "═"*58 + "╣")
    print("║   module1_gradient_descent.png                           ║")
    print("║   module2_convex_solvers.png                             ║")
    print("║   module3_dqn_agent.png                                  ║")
    print("╚" + "═"*58 + "╝\n")


if __name__ == "__main__":
    main()
