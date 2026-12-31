"""Reproducible experiment suite for the SCITOS G5 Wall-Following Robot study.

Runs:
  1. Exploratory sensor-physics & phase-space summary across all 4 laps (5,456 steps).
  2. 4-Fold Leave-One-Lap-Out Cross-Validation across 6 models:
       - Multinomial Logistic Regression (linear separability test)
       - RBF-Kernel SVM (static non-linear decision boundary)
       - Analytical Physics Corridor (3-parameter geometric law)
       - Causal Uni-LSTM (Raw 2-sensor, real-time deployable)
       - Causal Uni-LSTM (Physics-Augmented 5-feature: d_f, d_l, v_f, v_l, iTTC_f)
       - Non-Causal BiLSTM (exact PyTorch replication of MATLAB RobotExperiment.mlx)
  3. Ultrasonic Noise Robustness Stress Test (sigma = 0.00 to 0.15 m), comparing
     memoryless geometry, causal 1D Kalman + geometry, RBF-SVM, Causal Uni-LSTM
     (clean vs. noise-regularized), and Non-Causal BiLSTM.
  4. Transition-boundary accuracy (±2 steps around action switches) & real-time
     CPU single-step latency benchmark against the 111.1 ms (9 Hz) control budget.
  5. Closed-loop 2D differential-drive unicycle room simulation under clean
     (sigma=0) and realistic noisy (sigma=0.05 m) ultrasonic sensing.

Outputs:
  data/data_python/wall_following_robot/results/metrics.json
  data/data_python/wall_following_robot/results/ojs_demo_data.json
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from physics_models import (
    CLASSES,
    CLASS_TO_IDX,
    DT_SEC,
    FS_HZ,
    AnalyticalCorridorController,
    KalmanCorridorController,
    SequenceLSTMClassifier,
    build_l_room_segments,
    causal_kalman_filter_1d,
    extract_physics_features,
    simulate_closed_loop,
)

torch.set_num_threads(1)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = ROOT / "data/data_python/wall_following_robot/raw"
OUT_DIR = ROOT / "data/data_python/wall_following_robot/results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_laps() -> List[Tuple[str, np.ndarray, np.ndarray]]:
    laps = []
    for i in range(1, 5):
        df = pd.read_csv(RAW_DIR / f"turn{i}.csv")
        X = df[["front", "left"]].to_numpy(dtype=np.float32)
        y = df["direction"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
        laps.append((f"turn{i}", X, y))
    return laps


def _pad_batch(seqs: List[np.ndarray], ys: List[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences to longest length (matching MATLAB SequenceLength='longest')."""
    B = len(seqs)
    T_max = max(len(s) for s in seqs)
    D = seqs[0].shape[1]
    X_pad = np.zeros((B, T_max, D), dtype=np.float32)
    y_pad = np.full((B, T_max), -100, dtype=np.int64)
    for i, (s, y) in enumerate(zip(seqs, ys)):
        X_pad[i, : len(s)] = s
        y_pad[i, : len(y)] = y
    return torch.from_numpy(X_pad).to(DEVICE), torch.from_numpy(y_pad).to(DEVICE)


def train_sequence_model(
    train_seqs: List[np.ndarray],
    train_ys: List[np.ndarray],
    input_size: int,
    bidirectional: bool = False,
    epochs: int = 180,
    lr: float = 0.01,
    grad_clip: float = 1.0,
    noise_aug_sigma: float = 0.0,
    seed: int = 42,
) -> Tuple[SequenceLSTMClassifier, StandardScaler]:
    """Train sequence-to-sequence LSTM/BiLSTM matching MATLAB's Adam + grad_clip=1 setup."""
    set_seed(seed)
    scaler = StandardScaler()
    scaler.fit(np.vstack(train_seqs))

    model = SequenceLSTMClassifier(
        input_size=input_size,
        hidden_size=100,
        num_classes=len(CLASSES),
        bidirectional=bidirectional,
    ).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    scaled_seqs = [scaler.transform(s).astype(np.float32) for s in train_seqs]
    X_clean, y_batch = _pad_batch(scaled_seqs, train_ys)

    rng = np.random.default_rng(seed)
    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        if noise_aug_sigma > 0.0 and ep >= 10:
            noisy_scaled = []
            for s_raw in train_seqs:
                noisy_xy = np.clip(
                    s_raw[:, :2] + rng.normal(0.0, noise_aug_sigma, size=s_raw[:, :2].shape),
                    0.15,
                    5.0,
                )
                feat = extract_physics_features(noisy_xy) if input_size == 5 else noisy_xy
                noisy_scaled.append(scaler.transform(feat).astype(np.float32))
            X_in, _ = _pad_batch(noisy_scaled, train_ys)
        else:
            X_in = X_clean
        logits, _ = model(X_in)
        loss = criterion(logits.reshape(-1, len(CLASSES)), y_batch.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        sched.step()

    model = model.to("cpu")
    model.eval()
    return model, scaler


@torch.no_grad()
def predict_sequence_model(
    model: SequenceLSTMClassifier, scaler: StandardScaler, seq: np.ndarray
) -> np.ndarray:
    x_in = torch.tensor(scaler.transform(seq).astype(np.float32)).unsqueeze(0)
    logits, _ = model(x_in)
    return logits.squeeze(0).argmax(dim=-1).cpu().numpy()


def transition_mask(y: np.ndarray, radius: int = 2) -> np.ndarray:
    """Boolean mask of time steps within ±radius of a ground-truth action switch."""
    switches = np.where(y[1:] != y[:-1])[0] + 1
    mask = np.zeros(len(y), dtype=bool)
    for idx in switches:
        lo = max(0, idx - radius)
        hi = min(len(y), idx + radius + 1)
        mask[lo:hi] = True
    return mask


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    tmask = transition_mask(y_true, radius=2)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred) * 100.0), 2),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro") * 100.0), 2),
        "slight_left_f1": round(
            float(
                f1_score(y_true, y_pred, labels=[CLASS_TO_IDX["Slight-Left-Turn"]], average="macro")
                * 100.0
            ),
            2,
        ),
        "steady_acc": round(float(accuracy_score(y_true[~tmask], y_pred[~tmask]) * 100.0), 2),
        "transition_acc": round(float(accuracy_score(y_true[tmask], y_pred[tmask]) * 100.0), 2),
        "cm": confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist(),
    }


def benchmark_step_latency_ms(
    model: SequenceLSTMClassifier, scaler: StandardScaler, input_size: int, n_steps: int = 1000
) -> float:
    """Measure true single-step causal inference latency on CPU (ms/step)."""
    x_dummy = np.ones((1, input_size), dtype=np.float32)
    hc = None
    # Warmup
    with torch.no_grad():
        for _ in range(50):
            xt = torch.tensor(scaler.transform(x_dummy).astype(np.float32)).unsqueeze(0)
            _, hc = model(xt, hc)
    hc = None
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_steps):
            xt = torch.tensor(scaler.transform(x_dummy).astype(np.float32)).unsqueeze(0)
            logits, hc = model(xt, hc)
            _ = int(logits.argmax(dim=-1).item())
    t1 = time.perf_counter()
    return round((t1 - t0) * 1000.0 / n_steps, 4)


def main() -> None:
    t_start = time.perf_counter()
    laps = load_laps()
    print(f"Loaded {len(laps)} laps, total {sum(len(y) for _, _, y in laps)} samples.")

    # 1. Dataset summary
    lap_summaries = []
    all_X = np.vstack([X for _, X, _ in laps])
    all_y = np.concatenate([y for _, _, y in laps])
    for name, X, y in laps:
        switches = int(np.sum(y[1:] != y[:-1]))
        lap_summaries.append(
            {
                "lap": name,
                "n_samples": int(len(y)),
                "duration_s": round(len(y) / FS_HZ, 1),
                "transitions": switches,
                "transition_rate_pct": round(100.0 * switches / len(y), 2),
                "front_min": round(float(X[:, 0].min()), 3),
                "front_max": round(float(X[:, 0].max()), 3),
                "left_min": round(float(X[:, 1].min()), 3),
                "left_max": round(float(X[:, 1].max()), 3),
                "class_counts": {c: int(np.sum(y == CLASS_TO_IDX[c])) for c in CLASSES},
            }
        )

    class_stats = {}
    for c in CLASSES:
        idx = CLASS_TO_IDX[c]
        m = all_y == idx
        class_stats[c] = {
            "count": int(np.sum(m)),
            "share_pct": round(100.0 * float(np.mean(m)), 2),
            "front_min": round(float(all_X[m, 0].min()), 4),
            "front_max": round(float(all_X[m, 0].max()), 4),
            "left_min": round(float(all_X[m, 1].min()), 4),
            "left_max": round(float(all_X[m, 1].max()), 4),
        }

    # Precompute 5-feature physics sequences for all 4 laps
    laps_phys = [(name, extract_physics_features(X), y) for name, X, y in laps]

    # 2. 4-Fold Leave-One-Lap-Out Cross-Validation
    model_names = [
        "Multinomial LogReg (Linear)",
        "RBF-Kernel SVM (Static)",
        "Analytical Physics Corridor",
        "Causal Uni-LSTM (Raw 2-Sensor)",
        "Causal Uni-LSTM (Physics 5-Feat)",
        "Non-Causal BiLSTM (MATLAB Repl.)",
    ]
    oof_preds: Dict[str, List[np.ndarray]] = {m: [] for m in model_names}
    oof_true: List[np.ndarray] = []
    fold_metrics: Dict[str, List[Dict[str, object]]] = {m: [] for m in model_names}

    # Keep fold-4 (train=turn1..3, test=turn4) models for noise test & closed-loop sim
    fold4_models: Dict[str, object] = {}

    for hold_idx in range(4):
        test_name, X_te, y_te = laps[hold_idx]
        _, Xp_te, _ = laps_phys[hold_idx]
        tr_indices = [i for i in range(4) if i != hold_idx]
        X_tr_list = [laps[i][1] for i in tr_indices]
        Xp_tr_list = [laps_phys[i][1] for i in tr_indices]
        y_tr_list = [laps[i][2] for i in tr_indices]
        X_tr = np.vstack(X_tr_list)
        y_tr = np.concatenate(y_tr_list)
        oof_true.append(y_te)

        print(f"\n--- Fold {hold_idx + 1}/4 (Hold-out: {test_name}, n={len(y_te)}) ---")

        # (a) Linear Logistic Regression
        lr_scaler = StandardScaler().fit(X_tr)
        lr_clf = LogisticRegression(max_iter=1000, C=5.0)
        lr_clf.fit(lr_scaler.transform(X_tr), y_tr)
        pred_lr = lr_clf.predict(lr_scaler.transform(X_te))
        oof_preds["Multinomial LogReg (Linear)"].append(pred_lr)
        fold_metrics["Multinomial LogReg (Linear)"].append(eval_predictions(y_te, pred_lr))

        # (b) RBF-SVM
        svm_clf = SVC(C=20.0, gamma="scale", kernel="rbf")
        svm_clf.fit(lr_scaler.transform(X_tr), y_tr)
        pred_svm = svm_clf.predict(lr_scaler.transform(X_te))
        oof_preds["RBF-Kernel SVM (Static)"].append(pred_svm)
        fold_metrics["RBF-Kernel SVM (Static)"].append(eval_predictions(y_te, pred_svm))

        # (c) Analytical Physics Corridor
        phys_clf = AnalyticalCorridorController().fit(X_tr, y_tr)
        pred_phys = phys_clf.predict(X_te)
        oof_preds["Analytical Physics Corridor"].append(pred_phys)
        fold_metrics["Analytical Physics Corridor"].append(eval_predictions(y_te, pred_phys))

        # (d) Causal Uni-LSTM (Raw 2-Sensor)
        uni_raw, uni_raw_sc = train_sequence_model(
            X_tr_list, y_tr_list, input_size=2, bidirectional=False, epochs=180, lr=0.01, seed=42 + hold_idx
        )
        pred_uni_raw = predict_sequence_model(uni_raw, uni_raw_sc, X_te)
        oof_preds["Causal Uni-LSTM (Raw 2-Sensor)"].append(pred_uni_raw)
        fold_metrics["Causal Uni-LSTM (Raw 2-Sensor)"].append(eval_predictions(y_te, pred_uni_raw))

        # (e) Causal Uni-LSTM (Physics 5-Feat)
        uni_phys, uni_phys_sc = train_sequence_model(
            Xp_tr_list, y_tr_list, input_size=5, bidirectional=False, epochs=180, lr=0.01, seed=142 + hold_idx
        )
        pred_uni_phys = predict_sequence_model(uni_phys, uni_phys_sc, Xp_te)
        oof_preds["Causal Uni-LSTM (Physics 5-Feat)"].append(pred_uni_phys)
        fold_metrics["Causal Uni-LSTM (Physics 5-Feat)"].append(eval_predictions(y_te, pred_uni_phys))

        # (f) Non-Causal BiLSTM (MATLAB Replication)
        bi_raw, bi_raw_sc = train_sequence_model(
            X_tr_list, y_tr_list, input_size=2, bidirectional=True, epochs=180, lr=0.01, seed=242 + hold_idx
        )
        pred_bi = predict_sequence_model(bi_raw, bi_raw_sc, X_te)
        oof_preds["Non-Causal BiLSTM (MATLAB Repl.)"].append(pred_bi)
        fold_metrics["Non-Causal BiLSTM (MATLAB Repl.)"].append(eval_predictions(y_te, pred_bi))

        for m in model_names:
            fm = fold_metrics[m][-1]
            print(f"  {m:34s}: Acc={fm['accuracy']:6.2f}% | Macro-F1={fm['macro_f1']:6.2f}% | TransAcc={fm['transition_acc']:6.2f}%")

        if hold_idx == 3:
            fold4_models = {
                "lr": (lr_clf, lr_scaler),
                "svm": (svm_clf, lr_scaler),
                "phys": phys_clf,
                "uni_raw": (uni_raw, uni_raw_sc),
                "uni_phys": (uni_phys, uni_phys_sc),
                "bi_raw": (bi_raw, bi_raw_sc),
                "pred_bi_turn4": pred_bi,
                "pred_uni_raw_turn4": pred_uni_raw,
                "pred_uni_phys_turn4": pred_uni_phys,
                "pred_lr_turn4": pred_lr,
            }

    y_all_oof = np.concatenate(oof_true)
    cv_summary = {}
    for m in model_names:
        y_hat = np.concatenate(oof_preds[m])
        agg = eval_predictions(y_all_oof, y_hat)
        agg["per_lap_acc"] = [f["accuracy"] for f in fold_metrics[m]]
        agg["per_lap_macro_f1"] = [f["macro_f1"] for f in fold_metrics[m]]
        agg["causal"] = m != "Non-Causal BiLSTM (MATLAB Repl.)"
        cv_summary[m] = agg

    # 3. Noise-Regularized Causal Uni-LSTM (trained on laps 1..3 with sigma=0.05 m sensor noise)
    print("\n--- Training Noise-Regularized Causal Uni-LSTM (sigma=0.05 m) on laps 1..3 ---")
    uni_noisy, uni_noisy_sc = train_sequence_model(
        [laps[0][1], laps[1][1], laps[2][1]],
        [laps[0][2], laps[1][2], laps[2][2]],
        input_size=2,
        bidirectional=False,
        epochs=200,
        lr=0.01,
        noise_aug_sigma=0.05,
        seed=555,
    )
    kalman_clf = KalmanCorridorController(process_var=0.45).fit(
        np.vstack([laps[0][1], laps[1][1], laps[2][1]]),
        np.concatenate([laps[0][2], laps[1][2], laps[2][2]]),
    )

    # Ultrasonic Noise Stress Test on held-out turn4 (averaged across 5 random seeds)
    sigmas = [0.00, 0.02, 0.05, 0.08, 0.12, 0.15]
    noise_results = {
        "sigmas": sigmas,
        "Analytical Corridor (Memoryless)": [],
        "Kalman + Analytical Corridor": [],
        "RBF-SVM (Static)": [],
        "Causal Uni-LSTM (Clean-Trained)": [],
        "Causal Uni-LSTM (Noise-Regularized)": [],
        "Non-Causal BiLSTM (MATLAB)": [],
    }
    noise_chatter = {k: [] for k in noise_results if k != "sigmas"}
    _, X_t4, y_t4 = laps[3]
    true_switches_t4 = int(np.sum(y_t4[1:] != y_t4[:-1]))

    for sig in sigmas:
        n_seeds = 1 if sig == 0.0 else 5
        accs = {k: [] for k in noise_chatter}
        sws = {k: [] for k in noise_chatter}
        for sd in range(n_seeds):
            rng = np.random.default_rng(1000 + sd)
            if sig > 0.0:
                Xn = np.clip(X_t4 + rng.normal(0.0, sig, size=X_t4.shape), 0.15, 5.0).astype(np.float32)
            else:
                Xn = X_t4.copy()

            p_phys = fold4_models["phys"].predict(Xn)
            p_kf = kalman_clf.predict_sequence(Xn, meas_sigma=max(sig, 0.005))
            svm_clf, svm_sc = fold4_models["svm"]
            p_svm = svm_clf.predict(svm_sc.transform(Xn))
            p_uni = predict_sequence_model(*fold4_models["uni_raw"], Xn)
            p_uni_n = predict_sequence_model(uni_noisy, uni_noisy_sc, Xn)
            p_bi = predict_sequence_model(*fold4_models["bi_raw"], Xn)

            preds_map = {
                "Analytical Corridor (Memoryless)": p_phys,
                "Kalman + Analytical Corridor": p_kf,
                "RBF-SVM (Static)": p_svm,
                "Causal Uni-LSTM (Clean-Trained)": p_uni,
                "Causal Uni-LSTM (Noise-Regularized)": p_uni_n,
                "Non-Causal BiLSTM (MATLAB)": p_bi,
            }
            for k, pr in preds_map.items():
                accs[k].append(accuracy_score(y_t4, pr) * 100.0)
                sws[k].append(float(np.sum(pr[1:] != pr[:-1])))

        for k in noise_chatter:
            noise_results[k].append(round(float(np.mean(accs[k])), 2))
            noise_chatter[k].append(round(float(np.mean(sws[k])), 1))

    # 4. Single-step CPU latency benchmark
    lat_uni_raw = benchmark_step_latency_ms(*fold4_models["uni_raw"], input_size=2)
    lat_uni_phys = benchmark_step_latency_ms(*fold4_models["uni_phys"], input_size=5)
    t0 = time.perf_counter()
    for _ in range(10000):
        _ = fold4_models["phys"].predict(X_t4[:1])
    lat_phys = round((time.perf_counter() - t0) * 1000.0 / 10000.0, 5)
    latency_summary = {
        "control_budget_ms": round(DT_SEC * 1000.0, 2),
        "analytical_corridor_ms": lat_phys,
        "causal_uni_lstm_raw_ms": lat_uni_raw,
        "causal_uni_lstm_phys_ms": lat_uni_phys,
        "bilstm_causal_deployable": False,
    }

    # 5. Closed-Loop 2D Differential-Drive Unicycle Room Simulation
    print("\n--- Running Closed-Loop 2D Kinematic Room Simulations ---")
    segments = build_l_room_segments()
    sim_results = {}

    for regime_name, sim_sigma in [("clean_sonar", 0.0), ("noisy_sonar_5cm", 0.05)]:
        sim_results[regime_name] = {}

        # (1) Multinomial LogReg
        lr_clf, lr_sc = fold4_models["lr"]
        sim_results[regime_name]["Multinomial LogReg (Linear)"] = simulate_closed_loop(
            lambda df, dl, st: int(lr_clf.predict(lr_sc.transform([[df, dl]]))[0]),
            segments,
            n_steps=900,
            noise_sigma=sim_sigma,
            seed=77,
        )

        # (2) Analytical Physics Corridor (Memoryless)
        phys_c = fold4_models["phys"]
        sim_results[regime_name]["Analytical Corridor (Memoryless)"] = simulate_closed_loop(
            lambda df, dl, st: int(phys_c.predict(np.array([[df, dl]], dtype=np.float32))[0]),
            segments,
            n_steps=900,
            noise_sigma=sim_sigma,
            seed=77,
        )

        # (3) Causal Kalman + Analytical Corridor (stateful online filter)
        def make_kf_fn(sigma_val: float):
            r_var = max(sigma_val**2, 0.0004)
            q_var = 0.45
            F = np.array([[1.0, DT_SEC], [0.0, 1.0]])
            Q = q_var * np.array([[0.25 * DT_SEC**4, 0.5 * DT_SEC**3], [0.5 * DT_SEC**3, DT_SEC**2]])
            I2 = np.eye(2)
            state = {"init": False, "xf": None, "Pf": None, "xl": None, "Pl": None}

            def step_fn(df: float, dl: float, st: int) -> int:
                if not state["init"]:
                    state["xf"] = np.array([df, 0.0])
                    state["xl"] = np.array([dl, 0.0])
                    state["Pf"] = np.array([[r_var, 0.0], [0.0, 0.5]])
                    state["Pl"] = np.array([[r_var, 0.0], [0.0, 0.5]])
                    state["init"] = True
                else:
                    for key_x, key_p, z_val in [("xf", "Pf", df), ("xl", "Pl", dl)]:
                        x = F @ state[key_x]
                        P = F @ state[key_p] @ F.T + Q
                        S = P[0, 0] + r_var
                        K = P[:, 0] / S
                        x = x + K * (z_val - x[0])
                        P = (I2 - np.outer(K, np.array([1.0, 0.0]))) @ P
                        state[key_x], state[key_p] = x, P
                return int(phys_c.predict(np.array([[state["xf"][0], state["xl"][0]]], dtype=np.float32))[0])

            return step_fn

        sim_results[regime_name]["Kalman + Analytical Corridor"] = simulate_closed_loop(
            make_kf_fn(sim_sigma), segments, n_steps=900, noise_sigma=sim_sigma, seed=77
        )

        # (4) Causal Uni-LSTM (Clean-Trained)
        def make_lstm_fn(model_obj, sc_obj):
            st_hc = {"hc": None}

            def step_fn(df: float, dl: float, st: int) -> int:
                with torch.no_grad():
                    xt = torch.tensor(sc_obj.transform([[df, dl]]).astype(np.float32)).unsqueeze(0)
                    logits, hc_new = model_obj(xt, st_hc["hc"])
                    st_hc["hc"] = hc_new
                    return int(logits.argmax(dim=-1).item())

            return step_fn

        sim_results[regime_name]["Causal Uni-LSTM (Clean-Trained)"] = simulate_closed_loop(
            make_lstm_fn(*fold4_models["uni_raw"]),
            segments,
            n_steps=900,
            noise_sigma=sim_sigma,
            seed=77,
        )

        # (5) Causal Uni-LSTM (Noise-Regularized)
        sim_results[regime_name]["Causal Uni-LSTM (Noise-Regularized)"] = simulate_closed_loop(
            make_lstm_fn(uni_noisy, uni_noisy_sc),
            segments,
            n_steps=900,
            noise_sigma=sim_sigma,
            seed=77,
        )

        for cname, res in sim_results[regime_name].items():
            print(
                f"  [{regime_name:15s}] {cname:35s} | collided={str(res['collided']):5s} | "
                f"dist={res['distance_m']:5.1f}m | corridor={res['in_corridor_pct']:5.1f}% | "
                f"switches={res['action_switches']:3d} ({res['switch_rate_pct']:4.1f}%)"
            )

    # Save metrics.json
    metrics = {
        "dataset": {
            "total_samples": int(len(all_y)),
            "fs_hz": FS_HZ,
            "dt_ms": round(DT_SEC * 1000.0, 2),
            "total_duration_s": round(len(all_y) / FS_HZ, 1),
            "classes": CLASSES,
            "laps": lap_summaries,
            "class_stats": class_stats,
            "fitted_corridor_full": {
                "d_front_crit": round(fold4_models["phys"].params.d_front_crit, 4),
                "d_left_min": round(fold4_models["phys"].params.d_left_min, 4),
                "d_left_max": round(fold4_models["phys"].params.d_left_max, 4),
            },
        },
        "cv_4fold": cv_summary,
        "noise_stress": {
            "true_switches_turn4": true_switches_t4,
            "accuracy": noise_results,
            "switches": noise_chatter,
        },
        "latency": latency_summary,
        "closed_loop_sim": sim_results,
        "room_segments": [[list(a), list(b)] for a, b in segments],
        "turn4_trace": {
            "t_sec": [round(i / FS_HZ, 2) for i in range(len(y_t4))],
            "front": [round(float(v), 3) for v in X_t4[:, 0]],
            "left": [round(float(v), 3) for v in X_t4[:, 1]],
            "y_true": [int(v) for v in y_t4],
            "pred_lr": [int(v) for v in fold4_models["pred_lr_turn4"]],
            "pred_uni_raw": [int(v) for v in fold4_models["pred_uni_raw_turn4"]],
            "pred_uni_phys": [int(v) for v in fold4_models["pred_uni_phys_turn4"]],
            "pred_bi": [int(v) for v in fold4_models["pred_bi_turn4"]],
        },
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }

    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Compact OJS interactive demo payload
    ojs_payload = {
        "classes": CLASSES,
        "room_segments": [[list(a), list(b)] for a, b in segments],
        "corridor_default": metrics["dataset"]["fitted_corridor_full"],
        "turn4_sample": {
            "front": [round(float(v), 3) for v in X_t4[::2, 0]],
            "left": [round(float(v), 3) for v in X_t4[::2, 1]],
            "y_true": [int(v) for v in y_t4[::2]],
        },
        "noise_stress": metrics["noise_stress"],
    }
    (OUT_DIR / "ojs_demo_data.json").write_text(json.dumps(ojs_payload))
    print(f"\nSaved metrics.json & ojs_demo_data.json in {metrics['elapsed_s']}s.")


if __name__ == "__main__":
    main()
