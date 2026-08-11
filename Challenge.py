"""
Module 5 Week B — Applied Lab: Trees & Ensembles

Build and evaluate decision tree and random forest models on the Petra
Telecom churn dataset. Handle class imbalance honestly (class_weight as an
operating-point tool at a fixed threshold), evaluate with PR-AUC and
calibration, and demonstrate what tree models capture that linear models
cannot.

Complete the 12 functions below. See the lab guide for task-by-task detail.
Run with:  python lab_trees.py
Tests:     pytest tests/ -v
"""

import os

# Use a non-interactive matplotlib backend so plots save cleanly in CI
# and on headless environments.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             classification_report, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents", "contract_months"]


# ---------------------------------------------------------------------------
# Task 1
# ---------------------------------------------------------------------------

def load_and_split(filepath="data/telecom_churn.csv", random_state=42):
    """Load the Petra Telecom dataset and split 80/20 with stratification."""
    df = pd.read_csv(filepath)
    X = df[NUMERIC_FEATURES]
    y = df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Task 2
# ---------------------------------------------------------------------------

def build_decision_tree(X_train, y_train, max_depth=5, random_state=42):
    """Train a DecisionTreeClassifier."""
    dt = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    dt.fit(X_train, y_train)
    return dt


def compute_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error using equal-count (quantile) binning."""
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    n = len(y_true)

    order = np.argsort(y_prob)
    y_true_sorted = y_true[order]
    y_prob_sorted = y_prob[order]

    bins = np.array_split(np.arange(n), n_bins)

    ece = 0.0
    for bin_indices in bins:
        if len(bin_indices) == 0:
            continue
        bin_size = len(bin_indices)
        mean_prob = y_prob_sorted[bin_indices].mean()
        frac_positive = y_true_sorted[bin_indices].mean()
        ece += (bin_size / n) * abs(mean_prob - frac_positive)

    return ece


def compare_dt_calibration(X_train, X_test, y_train, y_test):
    """Compare calibration of an unbounded DT vs a depth-5 DT."""
    dt_unbounded = DecisionTreeClassifier(max_depth=None, random_state=42)
    dt_unbounded.fit(X_train, y_train)
    prob_unbounded = dt_unbounded.predict_proba(X_test)[:, 1]
    ece_unbounded = compute_ece(y_test, prob_unbounded)

    dt_depth5 = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt_depth5.fit(X_train, y_train)
    prob_depth5 = dt_depth5.predict_proba(X_test)[:, 1]
    ece_depth5 = compute_ece(y_test, prob_depth5)

    return {"ece_unbounded": ece_unbounded, "ece_depth_5": ece_depth5}


# ---------------------------------------------------------------------------
# Task 3
# ---------------------------------------------------------------------------

def build_random_forest(X_train, y_train, n_estimators=100, max_depth=10,
                        class_weight=None, random_state=42):
    """Train a RandomForestClassifier."""
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf


def get_feature_importances(model, feature_names):
    """Return a dict of feature_name -> importance, sorted descending."""
    importances = model.feature_importances_
    paired = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    return {name: float(imp) for name, imp in paired}


# ---------------------------------------------------------------------------
# Task 4
# ---------------------------------------------------------------------------

def evaluate_recall_at_threshold(model, X_test, y_test, threshold=0.5):
    """Recall for class 1 at a specified decision threshold."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return recall_score(y_test, y_pred, zero_division=0)


def compute_pr_auc(model, X_test, y_test):
    """PR-AUC (average precision) for the positive class."""
    y_prob = model.predict_proba(X_test)[:, 1]
    return average_precision_score(y_test, y_prob)


# ---------------------------------------------------------------------------
# Task 5
# ---------------------------------------------------------------------------

def plot_pr_curves(rf_default, rf_balanced, X_test, y_test, output_path):
    """Plot PR curves for both RF models on the same axes and save as PNG."""
    fig, ax = plt.subplots(figsize=(8, 6))

    PrecisionRecallDisplay.from_estimator(
        rf_default, X_test, y_test,
        name="RF Default", ax=ax
    )
    PrecisionRecallDisplay.from_estimator(
        rf_balanced, X_test, y_test,
        name="RF Balanced (class_weight='balanced')", ax=ax
    )

    ax.set_title("Precision-Recall Curves: Default vs Balanced Random Forest")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curves(rf_default, rf_balanced, X_test, y_test, output_path):
    """Plot calibration curves for both RF models and save as PNG."""
    fig, ax = plt.subplots(figsize=(8, 6))

    CalibrationDisplay.from_estimator(
        rf_default, X_test, y_test,
        n_bins=10, name="RF Default", ax=ax
    )
    CalibrationDisplay.from_estimator(
        rf_balanced, X_test, y_test,
        n_bins=10, name="RF Balanced (class_weight='balanced')", ax=ax
    )

    ax.set_title("Calibration Curves: Default vs Balanced Random Forest")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Task 6
# ---------------------------------------------------------------------------

def build_logistic_regression(X_train_scaled, y_train, random_state=42):
    """Train a LogisticRegression baseline on scaled features."""
    lr = LogisticRegression(max_iter=1000, random_state=random_state)
    lr.fit(X_train_scaled, y_train)
    return lr


def find_tree_vs_linear_disagreement(rf_model, lr_model, X_test_raw,
                                     X_test_scaled, y_test, feature_names,
                                     min_diff=0.15):
    """Find ONE test sample where RF and LR predicted probabilities differ most."""
    rf_probas = rf_model.predict_proba(X_test_raw)[:, 1]
    lr_probas = lr_model.predict_proba(X_test_scaled)[:, 1]

    diffs = np.abs(rf_probas - lr_probas)
    max_idx = int(np.argmax(diffs))
    max_diff = float(diffs[max_idx])

    if max_diff < min_diff:
        return None

    if hasattr(X_test_raw, "iloc"):
        feature_values = {name: float(X_test_raw.iloc[max_idx][name]) for name in feature_names}
    else:
        feature_values = {name: float(X_test_raw[max_idx, i]) for i, name in enumerate(feature_names)}

    if hasattr(y_test, "iloc"):
        true_label = int(y_test.iloc[max_idx])
    else:
        true_label = int(y_test[max_idx])

    return {
        "sample_idx": max_idx,
        "feature_values": feature_values,
        "rf_proba": float(rf_probas[max_idx]),
        "lr_proba": float(lr_probas[max_idx]),
        "prob_diff": max_diff,
        "true_label": true_label,
    }


# ===========================================================================
# CHALLENGE EXTENSIONS
# ===========================================================================

# ---------------------------------------------------------------------------
# Tier 1 — Threshold tuning
# ---------------------------------------------------------------------------

def sweep_thresholds(model, X_test, y_test,
                     thresholds=None, output_path="results/threshold_sweep.png"):
    """
    Sweep decision thresholds from 0.1 to 0.9 (step 0.05) for a fitted model.
    Plot precision, recall, and F1 vs threshold on one figure.

    Returns:
        Dict with keys:
          - 'best_f1_threshold'     : threshold that maximises F1
          - 'best_f1'               : the F1 value there
          - 'recall_80_threshold'   : lowest threshold where recall >= 0.80
                                      (None if never reached)
          - 'results_df'            : pd.DataFrame with columns
                                      [threshold, precision, recall, f1]
    """
    if thresholds is None:
        thresholds = np.arange(0.10, 0.91, 0.05)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_true = np.array(y_test)

    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f = f1_score(y_true, y_pred, zero_division=0)
        rows.append({"threshold": round(float(t), 3), "precision": p, "recall": r, "f1": f})

    df = pd.DataFrame(rows)

    # Identify key thresholds
    best_f1_idx = df["f1"].idxmax()
    best_f1_threshold = df.loc[best_f1_idx, "threshold"]
    best_f1 = df.loc[best_f1_idx, "f1"]

    recall_80_rows = df[df["recall"] >= 0.80]
    recall_80_threshold = float(recall_80_rows["threshold"].min()) if len(recall_80_rows) else None

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(df["threshold"], df["precision"], marker="o", label="Precision", color="#2196F3")
    ax.plot(df["threshold"], df["recall"],    marker="s", label="Recall",    color="#F44336")
    ax.plot(df["threshold"], df["f1"],        marker="^", label="F1 Score",  color="#4CAF50")

    ax.axvline(best_f1_threshold, color="#4CAF50", linestyle="--", alpha=0.7,
               label=f"Best F1 @ {best_f1_threshold:.2f}")
    if recall_80_threshold is not None:
        ax.axvline(recall_80_threshold, color="#F44336", linestyle=":", alpha=0.7,
                   label=f"Recall≥0.80 @ {recall_80_threshold:.2f}")

    ax.set_xlabel("Decision Threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Threshold Sweep: Precision, Recall, F1\n(Balanced Random Forest)", fontsize=13)
    ax.legend(loc="center right")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  Threshold sweep saved → {output_path}")

    return {
        "best_f1_threshold": best_f1_threshold,
        "best_f1": best_f1,
        "recall_80_threshold": recall_80_threshold,
        "results_df": df,
    }


# ---------------------------------------------------------------------------
# Tier 2 — Permutation importance
# ---------------------------------------------------------------------------

def compare_mdi_vs_permutation(rf_model, X_test, y_test, feature_names,
                                output_path="results/permutation_vs_mdi.png",
                                n_repeats=30, random_state=42):
    """
    Compare Mean Decrease in Impurity (MDI) importance with permutation
    importance on the test set for the top 10 features.

    Saves a side-by-side bar chart to output_path.

    Returns:
        Dict with keys 'mdi' and 'permutation', each a dict of
        {feature_name: importance_value} sorted descending.
    """
    # --- MDI importances ---
    mdi = dict(sorted(
        zip(feature_names, rf_model.feature_importances_),
        key=lambda x: x[1], reverse=True
    ))

    # --- Permutation importances ---
    perm_result = permutation_importance(
        rf_model, X_test, y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="average_precision",
        n_jobs=-1
    )
    perm = dict(sorted(
        zip(feature_names, perm_result.importances_mean),
        key=lambda x: x[1], reverse=True
    ))

    # Top-10 features union (keep ordering by MDI for consistent axis)
    top_features = list(mdi.keys())[:10]

    mdi_vals  = [mdi.get(f, 0.0) for f in top_features]
    perm_vals = [perm.get(f, 0.0) for f in top_features]

    x = np.arange(len(top_features))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width / 2, mdi_vals,  width, label="MDI (Mean Decrease Impurity)",
                   color="#1976D2", alpha=0.85)
    bars2 = ax.bar(x + width / 2, perm_vals, width, label="Permutation Importance (PR-AUC)",
                   color="#E53935", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(top_features, rotation=35, ha="right", fontsize=10)
    ax.set_ylabel("Importance", fontsize=12)
    ax.set_title("Feature Importance: MDI vs Permutation (Top 10 Features)\n"
                 "Balanced Random Forest — Test Set", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"  Permutation vs MDI chart saved → {output_path}")

    return {"mdi": mdi, "permutation": perm}


# ---------------------------------------------------------------------------
# Tier 3 — Custom voting ensemble
# ---------------------------------------------------------------------------

class CustomVotingEnsemble:
    """
    A hand-rolled sklearn-compatible voting ensemble.

    Supports majority-vote predict() and averaged predict_proba().
    Handles classifiers whose .classes_ arrays may differ in ordering.
    Does NOT need to inherit from sklearn base classes.

    Usage:
        ensemble = CustomVotingEnsemble(classifiers=[lr, dt_bal, rf_bal])
        # classifiers must already be FITTED before passing in.
        # fit() is a no-op that returns self (sklearn convention).
        preds  = ensemble.predict(X_test)
        probas = ensemble.predict_proba(X_test)
    """

    def __init__(self, classifiers):
        """
        Args:
            classifiers: list of already-fitted sklearn classifier objects.
        """
        self.classifiers = classifiers
        # Derive global class list from all constituent classifiers
        all_classes = set()
        for clf in classifiers:
            all_classes.update(clf.classes_.tolist())
        self.classes_ = np.array(sorted(all_classes))

    # ------------------------------------------------------------------
    # sklearn convention — fit is a no-op here because we accept fitted
    # classifiers at construction time.
    # ------------------------------------------------------------------
    def fit(self, X, y):
        """No-op: classifiers are assumed already fitted."""
        return self

    # ------------------------------------------------------------------

    def _aligned_proba(self, clf, X):
        """
        Return a probability array aligned to self.classes_, even when
        clf.classes_ is a subset or differently ordered.
        """
        clf_proba = clf.predict_proba(X)           # shape (n, len(clf.classes_))
        n = clf_proba.shape[0]
        aligned = np.zeros((n, len(self.classes_)))
        for local_idx, cls in enumerate(clf.classes_):
            global_idx = np.where(self.classes_ == cls)[0]
            if len(global_idx):
                aligned[:, global_idx[0]] = clf_proba[:, local_idx]
        return aligned

    def predict_proba(self, X):
        """Average predict_proba across all classifiers (aligned to self.classes_)."""
        probas = [self._aligned_proba(clf, X) for clf in self.classifiers]
        return np.mean(probas, axis=0)

    def predict(self, X):
        """Majority-vote prediction across all classifiers."""
        votes = np.array([clf.predict(X) for clf in self.classifiers])
        # votes shape: (n_classifiers, n_samples)
        # Majority vote per sample
        from scipy import stats
        mode_result = stats.mode(votes, axis=0)
        # scipy >= 1.9 returns a ModeResult; .mode may be 2D
        majority = np.array(mode_result.mode).ravel()
        return majority


def evaluate_custom_ensemble(ensemble, X_test, y_test):
    """
    Return classification_report string and PR-AUC for the ensemble.
    """
    y_pred  = ensemble.predict(X_test)
    y_proba = ensemble.predict_proba(X_test)[:, 1]

    report  = classification_report(y_test, y_pred, zero_division=0)
    pr_auc  = average_precision_score(y_test, y_proba)
    return report, pr_auc


# ===========================================================================
# Main
# ===========================================================================

def main():
    """Orchestrate all 7 lab tasks + 3 challenge tiers."""
    os.makedirs("results", exist_ok=True)

    # -----------------------------------------------------------------------
    # Task 1: Load + split
    # -----------------------------------------------------------------------
    result = load_and_split()
    if not result:
        print("load_and_split not implemented. Exiting.")
        return
    X_train, X_test, y_train, y_test = result
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  Churn rate: {y_train.mean():.2%}")

    # -----------------------------------------------------------------------
    # Task 2: Decision tree + calibration comparison
    # -----------------------------------------------------------------------
    dt = build_decision_tree(X_train, y_train)
    if dt is not None:
        print(f"\n--- Decision Tree (max_depth=5) ---")
        print(classification_report(y_test, dt.predict(X_test), zero_division=0))
        plt.figure(figsize=(14, 8))
        plot_tree(dt, feature_names=NUMERIC_FEATURES, max_depth=3,
                  filled=True, fontsize=8)
        plt.savefig("results/decision_tree.png", dpi=100, bbox_inches="tight")
        plt.close()

    cal = compare_dt_calibration(X_train, X_test, y_train, y_test)
    if cal:
        print(f"DT ECE (max_depth=None): {cal['ece_unbounded']:.3f}")
        print(f"DT ECE (max_depth=5):    {cal['ece_depth_5']:.3f}")

    # -----------------------------------------------------------------------
    # Task 3: Random forest + feature importances
    # -----------------------------------------------------------------------
    rf = build_random_forest(X_train, y_train)
    if rf is not None:
        print(f"\n--- Random Forest (max_depth=10) ---")
        imp = get_feature_importances(rf, NUMERIC_FEATURES)
        if imp:
            print("Feature importances:")
            for name, value in imp.items():
                print(f"  {name:<22s} {value:.3f}")

    # -----------------------------------------------------------------------
    # Task 4: Balanced RF + recall@0.5 + PR-AUC
    # -----------------------------------------------------------------------
    rf_bal = build_random_forest(X_train, y_train, class_weight="balanced")
    if rf is not None and rf_bal is not None:
        r_def = evaluate_recall_at_threshold(rf, X_test, y_test, threshold=0.5)
        r_bal = evaluate_recall_at_threshold(rf_bal, X_test, y_test, threshold=0.5)
        print(f"\n--- class_weight effect at default 0.5 threshold ---")
        print(f"  RF default recall@0.5:  {r_def:.3f}")
        print(f"  RF balanced recall@0.5: {r_bal:.3f}  (ratio: {r_bal / max(r_def, 1e-9):.2f}x)")

        auc_def = compute_pr_auc(rf, X_test, y_test)
        auc_bal = compute_pr_auc(rf_bal, X_test, y_test)
        print(f"\n--- PR-AUC (threshold-independent ranking quality) ---")
        print(f"  RF default:  {auc_def:.3f}")
        print(f"  RF balanced: {auc_bal:.3f}")
        print("Note: class_weight='balanced' shifts the operating point at a fixed "
              "threshold; it does not improve the underlying ranking (PR-AUC).")

        # Task 5: PR curves + calibration curves
        plot_pr_curves(rf, rf_bal, X_test, y_test, "results/pr_curves.png")
        plot_calibration_curves(rf, rf_bal, X_test, y_test, "results/calibration_curves.png")

    # -----------------------------------------------------------------------
    # Task 6: Tree-vs-linear disagreement
    # -----------------------------------------------------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    lr = build_logistic_regression(X_train_scaled, y_train)
    if rf is not None and lr is not None:
        d = find_tree_vs_linear_disagreement(
            rf, lr, X_test, X_test_scaled, y_test, NUMERIC_FEATURES
        )
        if d:
            print(f"\n--- Tree-vs-linear disagreement (sample idx={d['sample_idx']}) ---")
            print(f"  RF P(churn=1)={d['rf_proba']:.3f}  LR P(churn=1)={d['lr_proba']:.3f}")
            print(f"  |diff| = {d['prob_diff']:.3f}   true label = {d['true_label']}")
            print(f"  Feature values: {d['feature_values']}")

    # =======================================================================
    # CHALLENGE TIER 1 — Threshold sweep
    # =======================================================================
    print("\n" + "="*60)
    print("CHALLENGE TIER 1 — Threshold Sweep")
    print("="*60)

    if rf_bal is not None:
        tier1 = sweep_thresholds(
            rf_bal, X_test, y_test,
            output_path="results/threshold_sweep.png"
        )
        print(f"  Best F1 threshold : {tier1['best_f1_threshold']:.2f}  "
              f"(F1={tier1['best_f1']:.3f})")
        if tier1["recall_80_threshold"] is not None:
            print(f"  Recall≥80% starts at threshold : {tier1['recall_80_threshold']:.2f}")
        else:
            print("  Recall never reached 80% in the 0.10–0.90 sweep.")

        print("\n  Threshold sweep table (precision / recall / F1):")
        print(tier1["results_df"].to_string(index=False))

        print("\n  Business note (200 contacts/month budget):")
        print("  → Use the threshold that maximises F1 to balance precision and recall.")
        print("    Lower thresholds (e.g. recall≥0.80) capture more true churners but")
        print("    may exceed the 200-contact budget via false positives (wasted effort).")
        print("    Higher thresholds shrink the contact list but miss true churners")
        print("    (false negatives = lost revenue). The F1-optimal threshold is the")
        print("    best single-number trade-off unless the business assigns explicit")
        print("    costs to FP vs FN.")

    # =======================================================================
    # CHALLENGE TIER 2 — Permutation vs MDI
    # =======================================================================
    print("\n" + "="*60)
    print("CHALLENGE TIER 2 — Permutation Importance vs MDI")
    print("="*60)

    if rf_bal is not None:
        tier2 = compare_mdi_vs_permutation(
            rf_bal, X_test, y_test, NUMERIC_FEATURES,
            output_path="results/permutation_vs_mdi.png"
        )
        print("\n  MDI ranking (top 5):")
        for i, (k, v) in enumerate(list(tier2["mdi"].items())[:5], 1):
            print(f"    {i}. {k:<22s} {v:.4f}")

        print("\n  Permutation ranking (top 5):")
        for i, (k, v) in enumerate(list(tier2["permutation"].items())[:5], 1):
            print(f"    {i}. {k:<22s} {v:.4f}")

        print("\n  Discussion:")
        print("  MDI is computed at training time from node impurity reductions and is")
        print("  biased toward high-cardinality continuous features (e.g. total_charges,")
        print("  monthly_charges) because they offer more split points. Permutation")
        print("  importance shuffles each feature on the HELD-OUT test set and measures")
        print("  the drop in PR-AUC — so it reflects predictive value, not training")
        print("  convenience. When the two rankings disagree on a feature, permutation")
        print("  importance is the more trustworthy signal for decision-making.")

    # =======================================================================
    # CHALLENGE TIER 3 — Custom voting ensemble
    # =======================================================================
    print("\n" + "="*60)
    print("CHALLENGE TIER 3 — Custom Voting Ensemble")
    print("="*60)

    if rf is not None and rf_bal is not None and lr is not None:
        # Build a balanced decision tree (Week A-style, for variety)
        dt_bal = build_decision_tree(X_train, y_train, max_depth=5)

        # NOTE: lr was trained on X_train_scaled; the ensemble must route
        # each estimator to its correct feature space.  We wrap lr in a
        # thin sklearn Pipeline so it gets scaled X_test automatically.
        from sklearn.pipeline import Pipeline
        lr_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, random_state=42))
        ])
        lr_pipeline.fit(X_train, y_train)    # fits scaler + lr on raw X_train

        ensemble = CustomVotingEnsemble(classifiers=[lr_pipeline, dt_bal, rf_bal])

        report_ens, auc_ens = evaluate_custom_ensemble(ensemble, X_test, y_test)

        # Individual PR-AUCs for comparison
        auc_lr_pipe = average_precision_score(
            y_test, lr_pipeline.predict_proba(X_test)[:, 1]
        )
        auc_dt_bal = average_precision_score(
            y_test, dt_bal.predict_proba(X_test)[:, 1]
        )

        print(f"\n  PR-AUC comparison:")
        print(f"    LR (pipeline)   : {auc_lr_pipe:.3f}")
        print(f"    DT balanced     : {auc_dt_bal:.3f}")
        print(f"    RF balanced     : {auc_bal:.3f}")
        print(f"    Voting Ensemble : {auc_ens:.3f}")

        print("\n  Ensemble classification report:")
        print(report_ens)

        # Determine if ensemble beats best individual
        best_individual_auc = max(auc_lr_pipe, auc_dt_bal, auc_bal)
        if auc_ens >= best_individual_auc:
            print("  ✓ Ensemble OUTPERFORMS the best individual model on PR-AUC.")
        else:
            print("  ✗ Ensemble does NOT outperform the best individual model on PR-AUC.")
            print("    (This is expected when one model dominates; averaging can dilute a")
            print("     strong signal from the best model with noisier predictions.)")

        print("\n  When does voting help? Ensembles improve over individual models when")
        print("  the constituent models make *uncorrelated* errors. If RF already captures")
        print("  most of the signal, adding a weaker LR or shallow DT may not help and")
        print("  can hurt. Ensembling shines when you combine models with different")
        print("  inductive biases trained on the same data (or different feature subsets).")


if __name__ == "__main__":
    main()