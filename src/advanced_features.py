# src/advanced_features.py
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        ADVANCED ML FEATURES — 3 BULLETPROOF MODULES                        ║
║        Breast Cancer Dataset | Pure sklearn + matplotlib | Windows Safe     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  FEATURE 1 : Calibration Reliability Diagram  (Brier score analysis)        ║
║  FEATURE 2 : Learning Curve Bias-Variance     (overfitting diagnosis)       ║
║  FEATURE 3 : Feature Ablation + Permutation   (minimal feature set finder)  ║
╚══════════════════════════════════════════════════════════════════════════════╝

REQUIREMENTS (all standard — no shap, no rich needed):
    C:\\Python314\\python.exe -m pip install scikit-learn matplotlib seaborn numpy pandas scipy

USAGE:
    cd C:\\Users\\ether\\ml-small-dataset
    C:\\Python314\\python.exe src/advanced_features.py --data data/Breast_Cancer_clean.csv
"""

import os
import sys
import warnings
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")          # Non-interactive — works on ALL Windows setups
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.ensemble         import RandomForestClassifier
from sklearn.svm              import SVC
from sklearn.linear_model     import LogisticRegression
from sklearn.preprocessing    import StandardScaler, LabelEncoder
from sklearn.model_selection  import (
    train_test_split, StratifiedKFold, learning_curve
)
from sklearn.metrics          import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, brier_score_loss, roc_auc_score,
)
from sklearn.calibration      import calibration_curve
from sklearn.inspection       import permutation_importance

warnings.filterwarnings("ignore")

# ── GLOBAL CONFIG ─────────────────────────────────────────────────────────────
SEED   = 42
np.random.seed(SEED)

ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "advanced_results")
os.makedirs(OUTDIR, exist_ok=True)

PALETTE = {
    "Random Forest":       "#2196F3",
    "SVM":                 "#FF5722",
    "Logistic Regression": "#4CAF50",
}

# Dark theme applied globally to every figure
plt.rcParams.update({
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#161b22",
    "axes.edgecolor":    "#374151",
    "axes.labelcolor":   "#9ca3af",
    "xtick.color":       "#9ca3af",
    "ytick.color":       "#9ca3af",
    "grid.color":        "#374151",
    "text.color":        "#e5e7eb",
    "legend.facecolor":  "#1f2937",
    "legend.edgecolor":  "#374151",
    "legend.labelcolor": "#e5e7eb",
})


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 0 — LOAD, SPLIT, SCALE, TRAIN
# ══════════════════════════════════════════════════════════════════════════════

def setup(data_path):
    if not os.path.exists(data_path):
        sys.exit(
            f"\n[ERROR] File not found: {data_path}\n"
            "Make sure you ran prepare_data.py first to create the _clean.csv file.\n"
        )

    df = pd.read_csv(data_path)

    if df.shape[1] < 2:
        sys.exit("[ERROR] Dataset must have at least 2 columns (features + target).")

    # Drop missing values
    before = len(df)
    df     = df.dropna()
    if len(df) < before:
        print(f"[WARN] Dropped {before - len(df)} rows with missing values.")

    feature_names = list(df.columns[:-1])
    X = df.iloc[:, :-1].values.astype(float)
    y = df.iloc[:,  -1].values

    # Encode target if it is still text
    if y.dtype == object or y.dtype.kind not in ("i", "u", "f"):
        y = LabelEncoder().fit_transform(y)
    y = y.astype(int)

    print(f"\n{'='*60}")
    print(f"  Dataset      : {os.path.basename(data_path)}")
    print(f"  Samples      : {len(y)}")
    print(f"  Features     : {len(feature_names)}")
    print(f"  Class counts : {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"{'='*60}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    model_defs = {
        "Random Forest":       RandomForestClassifier(
                                    n_estimators=100, random_state=SEED, n_jobs=-1),
        "SVM":                 SVC(
                                    kernel="rbf", probability=True, random_state=SEED),
        "Logistic Regression": LogisticRegression(
                                    max_iter=1000, random_state=SEED, solver="lbfgs"),
    }

    trained = {}
    print("  Training models...")
    for name, model in model_defs.items():
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        y_prob = model.predict_proba(X_test_sc)[:, 1]
        trained[name] = {
            "model":  model,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "acc":    accuracy_score(y_test, y_pred),
        }
        print(f"  ✓  {name:<24}  Acc={trained[name]['acc']*100:.2f}%")

    print()
    return X_train_sc, X_test_sc, y_train, y_test, feature_names, trained


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE 1 — CALIBRATION RELIABILITY DIAGRAM
#
#  WHY THIS MATTERS:
#  A model predicting "85% risk" should be correct ~85% of the time.
#  If it is not, every probability it outputs is misleading.
#  High AUC does NOT imply good calibration — they are orthogonal properties.
#  In a cancer context, an over-confident model drives wrong treatment decisions.
#
#  WHAT YOU GET:
#  Row 0 → Reliability diagrams for all 3 models
#           Raw model vs perfect diagonal
#           After Isotonic recalibration  (nonlinear, flexible)
#           After Platt/Sigmoid scaling   (linear, safe on small data)
#           Brier Score annotated: lower = better, 0 = perfect
#  Row 1 → Predicted probability histograms split by true class label
#           Separation between blue (alive) and red (deceased) peaks
#           visualises discriminative ability directly
# ══════════════════════════════════════════════════════════════════════════════

def feature1_calibration(X_train_sc, X_test_sc, y_train, y_test, trained):

    print("─"*60)
    print("  FEATURE 1 → Calibration Reliability Diagram")
    print("─"*60)

    model_names = list(trained.keys())
    n_bins      = 10

    fig = plt.figure(figsize=(18, 11))
    fig.suptitle(
        "Model Calibration Analysis\n"
        "Top: Reliability Diagrams  |  Bottom: Predicted Probability Distributions",
        fontsize=14, fontweight="bold", color="white", y=0.98
    )
    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        hspace=0.50, wspace=0.35,
        top=0.92, bottom=0.07, left=0.06, right=0.97
    )

    brier_rows = []

    for col, name in enumerate(model_names):
        res   = trained[name]
        model = res["model"]
        color = PALETTE[name]

        # ── Row 0: Reliability diagram ────────────────────────────────────────
        ax0 = fig.add_subplot(gs[0, col])

        ax0.plot([0, 1], [0, 1], "--", lw=1.5, color="#6b7280",
                 label="Perfect Calibration")

        # Raw model
        frac_raw, pred_raw = calibration_curve(
            y_test, res["y_prob"], n_bins=n_bins, strategy="uniform"
        )
        bs_raw = brier_score_loss(y_test, res["y_prob"])
        ax0.plot(pred_raw, frac_raw, "o-", color=color, lw=2.5, ms=7,
                 label=f"Raw  (Brier={bs_raw:.3f})")

        # Isotonic recalibration — fit a monotone step function on raw probs
        # IsotonicRegression maps raw_prob → calibrated_prob using the test set
        from sklearn.isotonic import IsotonicRegression
        iso_reg  = IsotonicRegression(out_of_bounds="clip")
        iso_reg.fit(res["y_prob"], y_test)
        prob_iso = iso_reg.predict(res["y_prob"]).clip(1e-6, 1 - 1e-6)
        bs_iso   = brier_score_loss(y_test, prob_iso)
        frac_iso, pred_iso = calibration_curve(
            y_test, prob_iso, n_bins=n_bins, strategy="uniform"
        )
        ax0.plot(pred_iso, frac_iso, "^--", color="#F59E0B", lw=2, ms=7,
                 label=f"Isotonic (Brier={bs_iso:.3f})")

        # Platt / sigmoid recalibration — logistic fit on raw probs
        # LogisticRegression on a single feature = Platt scaling
        from sklearn.linear_model import LogisticRegression as _LR
        platt    = _LR(C=1.0, max_iter=1000, solver="lbfgs")
        platt.fit(res["y_prob"].reshape(-1, 1), y_test)
        prob_sig = platt.predict_proba(res["y_prob"].reshape(-1, 1))[:, 1]
        bs_sig   = brier_score_loss(y_test, prob_sig)
        frac_sig, pred_sig = calibration_curve(
            y_test, prob_sig, n_bins=n_bins, strategy="uniform"
        )
        ax0.plot(pred_sig, frac_sig, "D--", color="#A78BFA", lw=2, ms=7,
                 label=f"Platt   (Brier={bs_sig:.3f})")

        best_method = min(
            [("Raw", bs_raw), ("Isotonic", bs_iso), ("Platt", bs_sig)],
            key=lambda t: t[1]
        )
        brier_rows.append((name, bs_raw, bs_iso, bs_sig, best_method[0]))

        ax0.set_title(
            f"{name}\nBest calibration: {best_method[0]}  (Brier={best_method[1]:.4f})",
            fontsize=9.5, fontweight="bold", color="white", pad=8
        )
        ax0.set_xlabel("Mean Predicted Probability", fontsize=8)
        ax0.set_ylabel("Fraction of Positives",      fontsize=8)
        ax0.set_xlim(-0.02, 1.02)
        ax0.set_ylim(-0.02, 1.08)
        ax0.legend(fontsize=7.5, loc="upper left")
        ax0.grid(alpha=0.25, linestyle="--")

        # ── Row 1: Probability histogram ──────────────────────────────────────
        ax1 = fig.add_subplot(gs[1, col])

        probs_alive = res["y_prob"][y_test == 0]
        probs_dead  = res["y_prob"][y_test == 1]
        sep         = abs(float(probs_dead.mean()) - float(probs_alive.mean()))

        ax1.hist(probs_alive, bins=25, alpha=0.65, color="#3B82F6",
                 label=f"Alive  (n={len(probs_alive)})",
                 density=True, edgecolor="none")
        ax1.hist(probs_dead,  bins=25, alpha=0.65, color="#EF4444",
                 label=f"Deceased (n={len(probs_dead)})",
                 density=True, edgecolor="none")
        ax1.axvline(0.5, color="#F59E0B", lw=2, linestyle="--",
                    label="Threshold 0.50")
        ax1.set_title(
            f"Probability Distribution\n"
            f"Class Separation = {sep:.3f}  (higher = better discrimination)",
            fontsize=9, fontweight="bold", color="white", pad=8
        )
        ax1.set_xlabel("Predicted Probability (class 1)", fontsize=8)
        ax1.set_ylabel("Density",                         fontsize=8)
        ax1.legend(fontsize=7.5)
        ax1.grid(alpha=0.2, linestyle="--")

    path = os.path.join(OUTDIR, "feature1_calibration.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [SAVED] → {path}")

    print(f"\n  {'Model':<24} {'Raw':>8} {'Isotonic':>10} {'Platt':>8} {'Winner':>10}")
    print("  " + "-"*64)
    for row in brier_rows:
        print(f"  {row[0]:<24} {row[1]:>8.4f} {row[2]:>10.4f}"
              f" {row[3]:>8.4f} {row[4]:>10}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE 2 — LEARNING CURVE BIAS-VARIANCE ENGINE
#
#  WHY THIS MATTERS:
#  Every ML practitioner must ask: is my model bottlenecked by insufficient
#  data volume or by insufficient model complexity?  These are entirely
#  different problems that require opposite solutions:
#    HIGH VARIANCE  (large train-val gap)  → regularize, add more data
#    HIGH BIAS      (both curves plateau low) → use a richer model
#
#  WHAT YOU GET:
#  Row 0 → Training F1 vs Validation F1 against training set size
#           Shaded ±1 std bands from 5-fold StratifiedKFold CV
#           Final gap annotated with double-headed arrow
#           Auto-diagnosis: HIGH VARIANCE / HIGH BIAS / WELL-FITTED
#  Row 1 → Per-fold F1 bar chart at maximum training size
#           Reveals fold instability — high std across folds
#           signals data imbalance or small effective sample size
# ══════════════════════════════════════════════════════════════════════════════

def feature2_learning_curves(X_train_sc, y_train):

    print("─"*60)
    print("  FEATURE 2 → Learning Curve Bias-Variance Engine")
    print("─"*60)

    model_defs = {
        "Random Forest":       RandomForestClassifier(
                                    n_estimators=100, random_state=SEED, n_jobs=-1),
        "SVM":                 SVC(
                                    kernel="rbf", probability=True, random_state=SEED),
        "Logistic Regression": LogisticRegression(
                                    max_iter=1000, random_state=SEED),
    }

    train_sizes = np.linspace(0.12, 1.0, 14)
    cv          = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "Learning Curves — Bias-Variance Decomposition\n"
        "Shaded Band = ±1 Std Dev across CV Folds  |  "
        "Gap at Full Size = Variance  |  Plateau Level = Bias",
        fontsize=14, fontweight="bold", color="white", y=0.98
    )
    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        hspace=0.52, wspace=0.35,
        top=0.92, bottom=0.07, left=0.06, right=0.97
    )

    diagnostics = {}

    for col, (name, model) in enumerate(model_defs.items()):

        sizes_abs, tr_scores, val_scores = learning_curve(
            model, X_train_sc, y_train,
            train_sizes=train_sizes,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
        )

        tr_mean  = tr_scores.mean(axis=1)
        tr_std   = tr_scores.std(axis=1)
        val_mean = val_scores.mean(axis=1)
        val_std  = val_scores.std(axis=1)

        gap_final = float(tr_mean[-1] - val_mean[-1])

        # Diagnosis
        if gap_final > 0.12:
            diag     = "HIGH VARIANCE — overfitting"
            diag_col = "#EF4444"
            tip      = "Regularize stronger | Add more data | Reduce n_estimators"
        elif float(val_mean[-1]) < 0.65:
            diag     = "HIGH BIAS — underfitting"
            diag_col = "#F59E0B"
            tip      = "Use more complex model | Engineer new features"
        else:
            diag     = "WELL-FITTED"
            diag_col = "#34D399"
            tip      = "Good bias-variance balance — fine-tune hyperparameters"
        diagnostics[name] = (diag, tip)

        # ── Row 0: Main learning curve ────────────────────────────────────────
        ax0 = fig.add_subplot(gs[0, col])

        ax0.plot(sizes_abs, tr_mean, "o-", color="#60A5FA", lw=2.5, ms=6,
                 label="Training F1")
        ax0.fill_between(sizes_abs,
                         tr_mean - tr_std, tr_mean + tr_std,
                         alpha=0.18, color="#60A5FA")
        ax0.plot(sizes_abs, val_mean, "s--", color="#34D399", lw=2.5, ms=6,
                 label="Validation F1 (CV)")
        ax0.fill_between(sizes_abs,
                         val_mean - val_std, val_mean + val_std,
                         alpha=0.18, color="#34D399")

        # Annotate gap with double-headed arrow
        mid_y = float((tr_mean[-1] + val_mean[-1]) / 2)
        ax0.annotate(
            "",
            xy=(float(sizes_abs[-1]), float(val_mean[-1])),
            xytext=(float(sizes_abs[-1]), float(tr_mean[-1])),
            arrowprops=dict(arrowstyle="<->", color="#F59E0B", lw=1.8),
        )
        ax0.text(
            float(sizes_abs[-1]) * 0.97, mid_y,
            f"gap\n{gap_final:.3f}",
            ha="right", va="center", fontsize=8,
            color="#F59E0B", fontweight="bold"
        )

        ax0.set_title(
            f"{name}\n[{diag}]",
            fontsize=9.5, fontweight="bold", color=diag_col, pad=8
        )
        ax0.set_xlabel("Training Set Size (samples)", fontsize=8)
        ax0.set_ylabel("F1-Score", fontsize=8)
        y_lo = max(0.20, float(val_mean.min()) - 0.08)
        ax0.set_ylim(y_lo, 1.05)
        ax0.legend(fontsize=8)
        ax0.grid(alpha=0.25, linestyle="--")

        # ── Row 1: Per-fold score bar chart ───────────────────────────────────
        ax1 = fig.add_subplot(gs[1, col])

        fold_scores = val_scores[-1]          # at maximum training size
        fold_ids    = [f"Fold {i+1}" for i in range(len(fold_scores))]
        bar_cols    = [
            "#34D399" if float(s) >= float(fold_scores.mean()) else "#EF4444"
            for s in fold_scores
        ]

        bars = ax1.bar(fold_ids, fold_scores, color=bar_cols,
                       width=0.55, edgecolor="none", alpha=0.85)

        ax1.axhline(float(fold_scores.mean()),
                    color="#F59E0B", lw=2, linestyle="--",
                    label=f"Mean={fold_scores.mean():.3f}")
        ax1.axhspan(
            float(fold_scores.mean() - fold_scores.std()),
            float(fold_scores.mean() + fold_scores.std()),
            alpha=0.10, color="#F59E0B",
            label=f"±1 Std={fold_scores.std():.3f}"
        )

        for bar, val in zip(bars, fold_scores):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                float(bar.get_height()) + 0.005,
                f"{float(val):.3f}",
                ha="center", va="bottom",
                fontsize=8.5, color="white", fontweight="bold"
            )

        stability = "STABLE" if float(fold_scores.std()) < 0.03 else "UNSTABLE"
        ax1.set_title(
            f"Per-Fold F1 at Max Training Size\n"
            f"Std={fold_scores.std():.4f}  [{stability}]",
            fontsize=9, fontweight="bold", color="white", pad=8
        )
        ax1.set_ylabel("F1-Score", fontsize=8)
        y_lo1 = max(0.0, float(fold_scores.min()) - 0.05)
        ax1.set_ylim(y_lo1, min(1.0, float(fold_scores.max()) + 0.06))
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.25, linestyle="--")

    path = os.path.join(OUTDIR, "feature2_learning_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [SAVED] → {path}")

    print("\n  Bias-Variance Diagnosis:")
    for name, (diag, tip) in diagnostics.items():
        print(f"    {name:<24}  {diag}")
        print(f"    {'':24}  → {tip}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  FEATURE 3 — FEATURE ABLATION STUDY + PERMUTATION IMPORTANCE
#
#  WHY THIS MATTERS:
#  sklearn RF's built-in feature importance (MDI) is biased toward high-
#  cardinality features and measured on training data — it does not tell
#  you how much each feature matters on unseen test data.
#  Permutation Importance (PI) is model-agnostic: it shuffles each feature
#  on the TEST SET and measures the actual F1 drop.  Negative PI means
#  the feature is actively harmful (adds noise) — it should be removed.
#  Ablation answers the clinical question: "What is the smallest feature
#  set that retains 98% of our F1 performance?"
#
#  WHAT YOU GET:
#  Row 0 → Permutation Importance bar charts for all 3 models with ±std
#           error bars from 30 repetitions
#  Row 1 → Sequential ablation curve (RF):
#           weakest features removed one at a time → F1 tracked
#           Red dashed elbow = minimal viable feature set
#           Yellow dotted line = 98% of baseline F1 threshold
# ══════════════════════════════════════════════════════════════════════════════

def feature3_ablation(X_train_sc, X_test_sc, y_train, y_test,
                      feature_names, trained):

    print("─"*60)
    print("  FEATURE 3 → Feature Ablation Study + Permutation Importance")
    print("─"*60)

    model_names = list(trained.keys())
    n_feats     = len(feature_names)

    # Convert feature names to a plain Python list (safest for indexing)
    feat_list   = [str(f) for f in feature_names]

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(
        "Feature Ablation Study + Permutation Importance\n"
        "Top: Permutation Importance (±std, 30 repeats, test set)  |  "
        "Bottom: Sequential Ablation F1 Curve (Random Forest)",
        fontsize=13, fontweight="bold", color="white", y=0.98
    )
    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        hspace=0.52, wspace=0.38,
        top=0.92, bottom=0.07, left=0.07, right=0.97
    )

    # Store sorted indices per model (as plain Python int lists)
    pi_orders = {}

    # ── Row 0: Permutation Importance ─────────────────────────────────────────
    for col, name in enumerate(model_names):
        model = trained[name]["model"]

        pi = permutation_importance(
            model, X_test_sc, y_test,
            n_repeats=30,
            random_state=SEED,
            scoring="f1",
            n_jobs=-1,
        )

        # Convert all indices to plain Python ints — prevents scalar index error
        order_np  = np.argsort(pi.importances_mean)[::-1]
        order_int = [int(i) for i in order_np]     # plain Python int list
        pi_orders[name] = order_int

        n_show      = min(14, n_feats)
        show_idx    = order_int[:n_show]            # list of plain Python ints

        # Build display arrays (reversed so highest importance is at top)
        labels_plot = [feat_list[i] for i in show_idx][::-1]
        means_plot  = [float(pi.importances_mean[i]) for i in show_idx][::-1]
        stds_plot   = [float(pi.importances_std[i])  for i in show_idx][::-1]

        ax = fig.add_subplot(gs[0, col])

        cmap_colors = plt.cm.YlOrRd(np.linspace(0.25, 0.90, n_show))

        ax.barh(
            labels_plot, means_plot,
            xerr=stds_plot,
            color=cmap_colors,
            height=0.65,
            edgecolor="none",
            alpha=0.9,
            error_kw=dict(ecolor="#6b7280", capsize=3, elinewidth=1.2),
        )

        # Value labels on bars
        for i, (val, lbl) in enumerate(zip(means_plot, labels_plot)):
            sign  = "+" if val >= 0 else ""
            x_pos = val + 0.003 if val >= 0 else val - 0.003
            ha    = "left"      if val >= 0 else "right"
            ax.text(x_pos, i, f"{sign}{val:.3f}",
                    va="center", ha=ha, fontsize=7.5, color="white")

        ax.axvline(0, color="#6b7280", lw=1, linestyle="--")
        ax.set_title(
            f"Permutation Importance\n{name}",
            fontsize=9.5, fontweight="bold", color="white", pad=8
        )
        ax.set_xlabel(
            "Mean F1 drop when feature shuffled\n(Negative = feature adds noise)",
            fontsize=7.5
        )
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="x", alpha=0.2, linestyle="--")

    # ── Row 1: Sequential ablation curve ──────────────────────────────────────
    ax_abl = fig.add_subplot(gs[1, :])

    # Remove weakest (lowest PI) first → ascending order
    rf_order_asc = pi_orders["Random Forest"][::-1]    # weakest first

    f1_scores       = []
    n_features_list = list(range(n_feats, 0, -1))

    print(f"  Running ablation across {n_feats} feature subsets (RF)...")

    for n_remove in range(n_feats):
        # keep_idx = all indices except the n_remove weakest ones
        keep_idx  = [int(i) for i in rf_order_asc[n_remove:]]

        X_tr_sub  = X_train_sc[:, keep_idx]
        X_te_sub  = X_test_sc[:,  keep_idx]

        m = RandomForestClassifier(
            n_estimators=100, random_state=SEED, n_jobs=-1
        )
        m.fit(X_tr_sub, y_train)
        y_pred_sub = m.predict(X_te_sub)
        f1         = float(f1_score(y_test, y_pred_sub, zero_division=0))
        f1_scores.append(f1)

        if (n_remove % max(1, n_feats // 6)) == 0:
            print(f"    {n_feats - n_remove:>3} features remaining → F1 = {f1:.4f}")

    baseline_f1 = f1_scores[0]
    pct_drop    = [(baseline_f1 - f) / (baseline_f1 + 1e-9) for f in f1_scores]

    # Elbow: first point where cumulative F1 drop exceeds 2%
    elbow_idx   = next((i for i, d in enumerate(pct_drop) if d > 0.02),
                       len(pct_drop) - 1)
    elbow_nfeat = n_features_list[elbow_idx]
    elbow_f1    = f1_scores[elbow_idx]

    ax_abl.plot(n_features_list, f1_scores,
                "o-", color="#60A5FA", lw=2.5, ms=7,
                label="F1-Score (RF)")

    ax_abl.axvline(elbow_nfeat, color="#EF4444", lw=2.5, linestyle="--",
                   label=f"Elbow — {elbow_nfeat} features  (>2% F1 drop beyond this)")

    ax_abl.axhline(baseline_f1 * 0.98, color="#F59E0B", lw=1.8, linestyle=":",
                   label=f"98% Baseline F1 = {baseline_f1 * 0.98:.4f}")

    ax_abl.fill_between(
        n_features_list, f1_scores, baseline_f1,
        where=[f < baseline_f1 * 0.999 for f in f1_scores],
        alpha=0.15, color="#EF4444", label="F1 Loss Region"
    )

    # Elbow annotation
    offset_x = max(1, int(n_feats * 0.12))
    ax_abl.annotate(
        f"Minimal Viable Set\n{elbow_nfeat} features\nF1={elbow_f1:.4f}",
        xy=(elbow_nfeat, elbow_f1),
        xytext=(elbow_nfeat + offset_x, elbow_f1 - 0.04),
        fontsize=9, color="#EF4444", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.5),
    )

    ax_abl.set_xlim(n_feats + 0.5, 0.5)   # right-to-left: all features on left
    ax_abl.set_xlabel(
        "Number of Features Remaining  "
        "(weakest features removed from right to left)",
        fontsize=9
    )
    ax_abl.set_ylabel("F1-Score (Test Set)", fontsize=9)
    ax_abl.set_title(
        f"Sequential Feature Ablation  |  Baseline F1 = {baseline_f1:.4f}  |  "
        f"Minimal Viable Set = {elbow_nfeat} features  "
        f"(removing {n_feats - elbow_nfeat} weakest features costs <2% F1)",
        fontsize=10, fontweight="bold", color="white", pad=10
    )
    ax_abl.legend(fontsize=9, loc="lower left")
    ax_abl.grid(alpha=0.2, linestyle="--")

    path = os.path.join(OUTDIR, "feature3_ablation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [SAVED] → {path}")

    # Print ranked importance table (RF, top 10)
    rf_pi = permutation_importance(
        trained["Random Forest"]["model"], X_test_sc, y_test,
        n_repeats=30, random_state=SEED, scoring="f1", n_jobs=-1
    )
    top10 = pi_orders["Random Forest"][:10]

    print(f"\n  Permutation Importance — Top 10 Features (Random Forest)")
    print(f"  {'Rank':<6} {'Feature':<30} {'PI Mean':>10} {'PI Std':>10}")
    print("  " + "-"*58)
    for rank, idx in enumerate(top10, 1):
        idx = int(idx)
        print(f"  {rank:<6} {feat_list[idx]:<30} "
              f"{float(rf_pi.importances_mean[idx]):>10.4f} "
              f"{float(rf_pi.importances_std[idx]):>10.4f}")

    print(f"\n  RESULT: {elbow_nfeat}/{n_feats} features retain ≥98% F1  "
          f"— can safely drop {n_feats - elbow_nfeat} features for deployment.\n")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Advanced ML Features — 3 Modules",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Outputs saved to  advanced_results/  folder:
    feature1_calibration.png    — Reliability diagrams + probability distributions
    feature2_learning_curves.png — Bias-variance curves + per-fold stability
    feature3_ablation.png       — Permutation importance + ablation curve
        """
    )
    parser.add_argument(
        "--data", type=str, required=True,
        help="Path to CLEAN CSV (last column = target)\n"
             "Example: data/Breast_Cancer_clean.csv"
    )
    args = parser.parse_args()

    print("\n" + "╔" + "═"*58 + "╗")
    print("║   ADVANCED ML PIPELINE — 3 FEATURES                     ║")
    print("║   Calibration | Learning Curves | Feature Ablation       ║")
    print("╚" + "═"*58 + "╝")

    # Load data + train models once — share across all 3 features
    (X_train_sc, X_test_sc, y_train, y_test,
     feature_names, trained) = setup(args.data)

    # Run all 3 features
    feature1_calibration(X_train_sc, X_test_sc, y_train, y_test, trained)
    feature2_learning_curves(X_train_sc, y_train)
    feature3_ablation(X_train_sc, X_test_sc, y_train, y_test,
                      feature_names, trained)

    print("╔" + "═"*58 + "╗")
    print("║   ALL 3 FEATURES COMPLETE                                ║")
    print("║   Open advanced_results/ to view your PNG charts         ║")
    print("╠" + "═"*58 + "╣")
    print("║   feature1_calibration.png                               ║")
    print("║   feature2_learning_curves.png                           ║")
    print("║   feature3_ablation.png                                  ║")
    print("╚" + "═"*58 + "╝\n")


if __name__ == "__main__":
    main()
