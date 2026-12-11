"""
run_experiments.py
Reproducible Experimental Pipeline for:
"Explainable Machine Learning and Blockchain-Anchored Auditability for Detecting
Anomalous Polling-Unit Results in Anambra State, Nigeria (2023 Benchmark)"

Dataset Version: v2.0-anambra5720 (N = 5,720 Polling Units across 21 LGAs)
Random Seeds: [42, 104, 202, 305, 999]
"""

import os
import json
import time
import hashlib
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, roc_curve, precision_recall_curve
)

warnings.filterwarnings("ignore")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

SEEDS = [42, 104, 202, 305, 999]
N_PUS = 5720
N_LGAS = 21
ANOMALY_RATE = 0.045
RISK_THRESHOLD = 0.65

FEATURE_COLS = [
    "turnout_rate",
    "accred_vote_delta",
    "void_ratio",
    "lga_turnout_z",
    "lga_void_z",
    "winner_share",
    "runner_up_gap",
    "last_digit_05_flag",
    "upload_delay_mins",
    "is_night_upload",
]

REASON_CODE_MAP = {
    "accred_vote_delta": "RC01",
    "turnout_rate": "RC02",
    "lga_turnout_z": "RC02",
    "void_ratio": "RC03",
    "lga_void_z": "RC03",
    "winner_share": "RC04",
    "runner_up_gap": "RC04",
    "last_digit_05_flag": "RC05",
    "upload_delay_mins": "RC05",
    "is_night_upload": "RC05",
}


def extract_forensic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["turnout_rate"] = out["votes_cast"] / np.maximum(1, out["registered_voters"])
    out["accred_vote_delta"] = out["accredited_bvas"] - out["votes_cast"]
    out["void_ratio"] = out["void_votes"] / np.maximum(1, out["votes_cast"])

    lga_med_t = out.groupby("lga_id")["turnout_rate"].transform("median")
    lga_mad_t = out.groupby("lga_id")["turnout_rate"].transform(
        lambda s: np.maximum(0.02, 1.4826 * np.median(np.abs(s - np.median(s))))
    )
    out["lga_turnout_z"] = (out["turnout_rate"] - lga_med_t) / lga_mad_t

    lga_med_v = out.groupby("lga_id")["void_ratio"].transform("median")
    lga_mad_v = out.groupby("lga_id")["void_ratio"].transform(
        lambda s: np.maximum(0.005, 1.4826 * np.median(np.abs(s - np.median(s))))
    )
    out["lga_void_z"] = (out["void_ratio"] - lga_med_v) / lga_mad_v

    party_cols = ["lp_votes", "pdp_votes", "apga_votes", "apc_votes", "other_14_parties_votes"]
    sorted_parties = np.sort(out[party_cols].values, axis=1)
    denom_valid = np.maximum(1, out["valid_votes"].values)
    out["winner_share"] = sorted_parties[:, -1] / denom_valid
    out["runner_up_gap"] = (sorted_parties[:, -1] - sorted_parties[:, -2]) / denom_valid

    top4 = out[["lp_votes", "pdp_votes", "apga_votes", "apc_votes"]].values
    out["last_digit_05_flag"] = ((top4 % 5) == 0).mean(axis=1)
    return out


def generate_anambra_synthetic_dataset(seed: int = 42, save_csv: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lga_weights = rng.dirichlet(np.ones(N_LGAS) * 12.0)
    lga_counts = rng.multinomial(N_PUS, lga_weights)
    lga_ids = np.repeat(np.arange(1, N_LGAS + 1), lga_counts)

    lga_turnout_shift = rng.normal(0.0, 0.035, size=N_LGAS)
    reg_raw = rng.normal(loc=443.4, scale=135.0, size=N_PUS)
    registered = np.clip(np.round(reg_raw), 120, 1150).astype(int)
    scale_factor = 2536156.0 / registered.sum()
    registered = np.clip(np.round(registered * scale_factor), 120, 1200).astype(int)

    base_acc_rate = np.clip(
        rng.beta(4.4, 13.3, size=N_PUS) + lga_turnout_shift[lga_ids - 1],
        0.04, 0.68
    )
    accredited = np.minimum(registered, np.round(registered * base_acc_rate).astype(int))
    accredited = np.maximum(accredited, 10)

    abstention = rng.choice([0, 1, 2, 3], size=N_PUS, p=[0.62, 0.24, 0.10, 0.04])
    votes_cast = np.maximum(1, accredited - abstention)

    void_rates = np.clip(rng.beta(1.8, 102.0, size=N_PUS), 0.0, 0.08)
    void_votes = np.round(votes_cast * void_rates).astype(int)
    valid_votes = np.maximum(1, votes_cast - void_votes)

    alpha = np.array([95.24, 1.47, 1.20, 0.83, 1.26]) * 0.65
    shares = rng.dirichlet(alpha, size=N_PUS)

    party_counts = np.zeros((N_PUS, 5), dtype=int)
    for i in range(N_PUS):
        party_counts[i] = rng.multinomial(valid_votes[i], shares[i])

    lp_votes = party_counts[:, 0]
    pdp_votes = party_counts[:, 1]
    apga_votes = party_counts[:, 2]
    apc_votes = party_counts[:, 3]
    other_votes = party_counts[:, 4]

    upload_delay = np.clip(rng.lognormal(mean=4.4, sigma=0.75, size=N_PUS), 15, 960)
    is_night = ((upload_delay >= 570) & (upload_delay <= 870)).astype(int)

    labels = np.zeros(N_PUS, dtype=int)
    anomaly_types = np.array(["CLEAN"] * N_PUS, dtype=object)

    n_anom = int(round(N_PUS * ANOMALY_RATE))
    anom_indices = rng.choice(N_PUS, size=n_anom, replace=False)
    splits = np.array_split(anom_indices, 5)

    for idx in splits[0]:
        labels[idx] = 1
        anomaly_types[idx] = "A1_OVER_VOTING"
        excess = max(2, int(round(accredited[idx] * rng.uniform(0.02, 0.22))))
        votes_cast[idx] = accredited[idx] + excess
        valid_votes[idx] = max(1, votes_cast[idx] - void_votes[idx])
        lp_votes[idx] += (valid_votes[idx] - (lp_votes[idx] + pdp_votes[idx] + apga_votes[idx] + apc_votes[idx] + other_votes[idx]))

    for idx in splits[1]:
        labels[idx] = 1
        anomaly_types[idx] = "A2_VOTE_PADDING"
        padded_rate = np.clip(rng.uniform(0.55, 0.88), 0.50, 0.96)
        accredited[idx] = int(round(registered[idx] * padded_rate))
        votes_cast[idx] = accredited[idx] - rng.integers(0, 2)
        void_votes[idx] = int(round(votes_cast[idx] * rng.uniform(0.005, 0.02)))
        valid_votes[idx] = votes_cast[idx] - void_votes[idx]
        p_draw = rng.multinomial(valid_votes[idx], [0.94, 0.02, 0.015, 0.01, 0.015])
        lp_votes[idx], pdp_votes[idx], apga_votes[idx], apc_votes[idx], other_votes[idx] = p_draw

    for idx in splits[2]:
        labels[idx] = 1
        anomaly_types[idx] = "A3_VOID_INFLATION"
        v_rate = rng.uniform(0.08, 0.22)
        void_votes[idx] = max(5, int(round(votes_cast[idx] * v_rate)))
        valid_votes[idx] = max(1, votes_cast[idx] - void_votes[idx])
        p_draw = rng.multinomial(valid_votes[idx], shares[idx])
        lp_votes[idx], pdp_votes[idx], apga_votes[idx], apc_votes[idx], other_votes[idx] = p_draw

    for idx in splits[3]:
        labels[idx] = 1
        anomaly_types[idx] = "A4_CLIENTELIST_SWING"
        alt_shares = rng.dirichlet([18.0, 12.0, 10.0, 8.0, 5.0])
        p_draw = rng.multinomial(valid_votes[idx], alt_shares)
        lp_votes[idx], pdp_votes[idx], apga_votes[idx], apc_votes[idx], other_votes[idx] = p_draw

    for idx in splits[4]:
        labels[idx] = 1
        anomaly_types[idx] = "A5_ROUNDED_DELAYED_SHEET"
        base_step = rng.choice([5, 10], p=[0.45, 0.55])
        lp_votes[idx] = max(5, int(round(lp_votes[idx] / base_step) * base_step))
        pdp_votes[idx] = int(round(pdp_votes[idx] / 5) * 5)
        apga_votes[idx] = int(round(apga_votes[idx] / 5) * 5)
        apc_votes[idx] = int(round(apc_votes[idx] / 5) * 5)
        other_votes[idx] = int(round(other_votes[idx] / 5) * 5)
        valid_votes[idx] = lp_votes[idx] + pdp_votes[idx] + apga_votes[idx] + apc_votes[idx] + other_votes[idx]
        votes_cast[idx] = valid_votes[idx] + void_votes[idx]
        if votes_cast[idx] > accredited[idx]:
            accredited[idx] = votes_cast[idx] + rng.integers(0, 3)
        upload_delay[idx] = rng.uniform(580, 920)
        is_night[idx] = 1

    df = pd.DataFrame({
        "pu_id": [f"AN-{lga:02d}-{i+1:04d}" for i, lga in enumerate(lga_ids)],
        "lga_id": lga_ids,
        "registered_voters": registered,
        "accredited_bvas": accredited,
        "votes_cast": votes_cast,
        "valid_votes": valid_votes,
        "void_votes": void_votes,
        "lp_votes": lp_votes,
        "pdp_votes": pdp_votes,
        "apga_votes": apga_votes,
        "apc_votes": apc_votes,
        "other_14_parties_votes": other_votes,
        "upload_delay_mins": np.round(upload_delay, 2),
        "is_night_upload": is_night,
        "is_anomaly": labels,
        "anomaly_type": anomaly_types,
    })

    df = extract_forensic_features(df)
    if save_csv and seed == 42:
        df.to_csv("data/anambra_2023_pu_synthetic_v2.csv", index=False)
    return df


class HybridElectoralXAIDetector:
    def __init__(self, random_state: int = 42, if_weight: float = 0.35):
        self.random_state = random_state
        self.if_weight = if_weight
        self.iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=random_state)
        self.rf = RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=4,
            class_weight="balanced", random_state=random_state
        )
        self.if_min = 0.0
        self.if_max = 1.0
        self.explainer = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.iso.fit(X_train[y_train == 0])
        raw_train = -self.iso.decision_function(X_train[y_train == 0])
        self.if_min = float(np.percentile(raw_train, 1))
        self.if_max = float(np.percentile(raw_train, 99))
        self.rf.fit(X_train, y_train)
        if HAS_SHAP:
            self.explainer = shap.TreeExplainer(self.rf)

    def predict_scores(self, X_eval: np.ndarray) -> np.ndarray:
        raw_if = -self.iso.decision_function(X_eval)
        s_if = np.clip((raw_if - self.if_min) / (self.if_max - self.if_min + 1e-9), 0.0, 1.0)
        p_rf = self.rf.predict_proba(X_eval)[:, 1]
        return self.if_weight * s_if + (1.0 - self.if_weight) * p_rf

    def explain_instances(self, X_eval: np.ndarray) -> list:
        if HAS_SHAP and self.explainer is not None:
            sv = self.explainer.shap_values(X_eval)
            pos_sv = sv[1] if isinstance(sv, list) else sv[:, :, 1]
        else:
            pos_sv = np.zeros_like(X_eval, dtype=float)
            n_trees = len(self.rf.estimators_)
            for tree in self.rf.estimators_:
                t = tree.tree_
                node_indicator = tree.decision_path(X_eval)
                for row_idx in range(X_eval.shape[0]):
                    path = node_indicator.indices[
                        node_indicator.indptr[row_idx]:node_indicator.indptr[row_idx + 1]
                    ]
                    for step in range(len(path) - 1):
                        curr_n, next_n = path[step], path[step + 1]
                        feat = t.feature[curr_n]
                        if feat >= 0:
                            v_curr = t.value[curr_n][0]
                            p_curr = v_curr[1] / max(1e-9, v_curr.sum())
                            v_next = t.value[next_n][0]
                            p_next = v_next[1] / max(1e-9, v_next.sum())
                            pos_sv[row_idx, feat] += (p_next - p_curr) / n_trees
        return [FEATURE_COLS[int(np.argmax(row))] for row in pos_sv]


def benchmark_plain_hash_chain(df: pd.DataFrame) -> dict:
    prev_hash = "0" * 64
    latencies_ms = []
    for row in df.itertuples(index=False):
        t0 = time.perf_counter()
        payload = json.dumps({
            "pu_id": row.pu_id,
            "lga_id": int(row.lga_id),
            "acc": int(row.accredited_bvas),
            "cast": int(row.votes_cast),
            "valid": int(row.valid_votes),
            "void": int(row.void_votes),
            "lp": int(row.lp_votes),
            "prev": prev_hash,
        }, sort_keys=True, separators=(",", ":"))
        prev_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": float(np.mean(latencies_ms)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "throughput_tps": float(1000.0 / np.mean(latencies_ms)),
    }


def ci95(arr):
    mean = float(np.mean(arr))
    se = float(stats.sem(arr))
    h = se * stats.t.ppf(0.975, len(arr) - 1)
    return mean, h


def run_all_benchmarks():
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    metrics_store = {
        m: {"prec": [], "rec": [], "f1": [], "auc": [], "pr_auc": [], "fpr_all": [], "fpr_landslide": []}
        for m in ["RuleBaseline", "IsolationForest", "RandomForest", "HybridXAI"]
    }
    expected_rc_by_class = {
        "A1_OVER_VOTING": {"RC01"},
        "A2_VOTE_PADDING": {"RC02"},
        "A3_VOID_INFLATION": {"RC03"},
        "A4_CLIENTELIST_SWING": {"RC04"},
        "A5_ROUNDED_DELAYED_SHEET": {"RC05"},
    }
    class_recalls = {k: [] for k in expected_rc_by_class}
    class_fidelity = {k: [] for k in expected_rc_by_class}
    last_scores = {}

    for seed in SEEDS:
        df = generate_anambra_synthetic_dataset(seed=seed, save_csv=(seed == 42))
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        train_idx, test_idx = next(splitter.split(df, df["anomaly_type"]))
        train_df, test_df = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()

        X_train = train_df[FEATURE_COLS].values
        y_train = train_df["is_anomaly"].values
        X_test = test_df[FEATURE_COLS].values
        y_test = test_df["is_anomaly"].values

        clean_mask = (y_test == 0)
        landslide_clean_mask = clean_mask & (test_df["winner_share"].values >= 0.95)

        rule_score = np.clip(
            (test_df["accred_vote_delta"].values < 0).astype(float) * 0.90
            + (test_df["void_ratio"].values > 0.10).astype(float) * 0.85
            + (test_df["turnout_rate"].values > 0.85).astype(float) * 0.80,
            0.0, 1.0
        )
        rule_pred = (rule_score >= 0.50).astype(int)

        iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=seed)
        iso.fit(X_train[y_train == 0])
        raw_if = -iso.decision_function(X_test)
        iso_score = np.clip((raw_if - raw_if.min()) / (raw_if.max() - raw_if.min() + 1e-9), 0.0, 1.0)
        iso_pred = (iso_score >= RISK_THRESHOLD).astype(int)

        rf = RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=4,
            class_weight="balanced", random_state=seed
        )
        rf.fit(X_train, y_train)
        rf_score = rf.predict_proba(X_test)[:, 1]
        rf_pred = (rf_score >= RISK_THRESHOLD).astype(int)

        hybrid = HybridElectoralXAIDetector(random_state=seed, if_weight=0.35)
        hybrid.fit(X_train, y_train)
        hyb_score = hybrid.predict_scores(X_test)
        hyb_pred = (hyb_score >= RISK_THRESHOLD).astype(int)

        for name, sc, pr in [
            ("RuleBaseline", rule_score, rule_pred),
            ("IsolationForest", iso_score, iso_pred),
            ("RandomForest", rf_score, rf_pred),
            ("HybridXAI", hyb_score, hyb_pred),
        ]:
            metrics_store[name]["prec"].append(precision_score(y_test, pr, zero_division=0))
            metrics_store[name]["rec"].append(recall_score(y_test, pr, zero_division=0))
            metrics_store[name]["f1"].append(f1_score(y_test, pr, zero_division=0))
            metrics_store[name]["auc"].append(roc_auc_score(y_test, sc))
            metrics_store[name]["pr_auc"].append(average_precision_score(y_test, sc))
            metrics_store[name]["fpr_all"].append(pr[clean_mask].mean())
            metrics_store[name]["fpr_landslide"].append(pr[landslide_clean_mask].mean())

        top_feats = hybrid.explain_instances(X_test)
        top_rcs = [REASON_CODE_MAP[f] for f in top_feats]
        for a_type, valid_rcs in expected_rc_by_class.items():
            idx_c = np.where(test_df["anomaly_type"].values == a_type)[0]
            detected = idx_c[hyb_pred[idx_c] == 1]
            class_recalls[a_type].append(len(detected) / max(1, len(idx_c)))
            if len(detected) > 0:
                matched = sum(1 for i in detected if top_rcs[i] in valid_rcs)
                class_fidelity[a_type].append(matched / len(detected))

        if seed == 42:
            last_scores = {
                "Rule Baseline": rule_score,
                "Isolation Forest": iso_score,
                "Random Forest": rf_score,
                "Hybrid XAI (Proposed)": hyb_score,
                "hyb_pred": hyb_pred,
                "y_test": y_test,
            }

    df42 = generate_anambra_synthetic_dataset(seed=42, save_csv=False)
    hc_stats = benchmark_plain_hash_chain(df42)

    summary = {"models": {}, "per_class": {}, "loato": {}, "hash_chain_baseline": hc_stats}
    for name, vals in metrics_store.items():
        p_m, p_h = ci95(vals["prec"])
        r_m, r_h = ci95(vals["rec"])
        f_m, f_h = ci95(vals["f1"])
        a_m, a_h = ci95(vals["auc"])
        pa_m, pa_h = ci95(vals["pr_auc"])
        fa_m, fa_h = ci95(vals["fpr_all"])
        fl_m, fl_h = ci95(vals["fpr_landslide"])
        summary["models"][name] = {
            "precision": f"{p_m:.3f} +/- {p_h:.3f}",
            "recall": f"{r_m:.3f} +/- {r_h:.3f}",
            "f1": f"{f_m:.3f} +/- {f_h:.3f}",
            "roc_auc": f"{a_m:.3f} +/- {a_h:.3f}",
            "pr_auc": f"{pa_m:.3f} +/- {pa_h:.3f}",
            "clean_fpr_pct": f"{fa_m*100:.2f}% +/- {fa_h*100:.2f}%",
            "landslide_fpr_pct": f"{fl_m*100:.2f}% +/- {fl_h*100:.2f}%",
        }
    for a_type in expected_rc_by_class:
        rm, rh = ci95(class_recalls[a_type])
        fm, fh = ci95(class_fidelity[a_type])
        summary["per_class"][a_type] = {
            "recall_pct": f"{rm*100:.1f}% +/- {rh*100:.1f}%",
            "fidelity_pct": f"{fm*100:.1f}% +/- {fh*100:.1f}%",
        }
    for held_out in expected_rc_by_class:
        tr = df42[df42["anomaly_type"] != held_out]
        te_unseen = df42[df42["anomaly_type"] == held_out]
        det = HybridElectoralXAIDetector(random_state=42, if_weight=0.35)
        det.fit(tr[FEATURE_COLS].values, tr["is_anomaly"].values)
        sc_u = det.predict_scores(te_unseen[FEATURE_COLS].values)
        summary["loato"][held_out] = f"{(sc_u >= RISK_THRESHOLD).mean()*100:.1f}%"

    with open("results/experimental_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    y_test = last_scores["y_test"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for label in ["Rule Baseline", "Isolation Forest", "Random Forest", "Hybrid XAI (Proposed)"]:
        fpr, tpr, _ = roc_curve(y_test, last_scores[label])
        auc_v = roc_auc_score(y_test, last_scores[label])
        axes[0].plot(fpr, tpr, lw=2, label=f"{label} (AUC={auc_v:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("A. ROC Curves (Seed 42 Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.3)

    for label in ["Rule Baseline", "Isolation Forest", "Random Forest", "Hybrid XAI (Proposed)"]:
        prec, rec, _ = precision_recall_curve(y_test, last_scores[label])
        ap_v = average_precision_score(y_test, last_scores[label])
        axes[1].plot(rec, prec, lw=2, label=f"{label} (AP={ap_v:.3f})")
    axes[1].set_title("B. Precision-Recall Curves (4.5% Prevalence)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(alpha=0.3)

    cm = confusion_matrix(y_test, last_scores["hyb_pred"])
    axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Pred Clean", "Pred Flagged"])
    axes[2].set_yticklabels(["Actual Clean", "Actual Anomaly"])
    axes[2].set_title("C. Confusion Matrix (Hybrid XAI, Seed 42)")
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, f"{cm[i, j]}", ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/figure_4_1_detection_evaluation.png", dpi=300)
    plt.close()
    print("Completed benchmark run and saved outputs to data/ and results/.")


if __name__ == "__main__":
    run_all_benchmarks()
