#!/usr/bin/env python3
"""Step 2 (GPU 12 corex:4.4.0): Train lightweight 1D-ResConv-BiGRU models:
  - Task 2A (M3_BiGRU_StickInverter): real-time millisecond stick command inverter on
    24 train pilots (Split-A), evaluated ZERO-SHOT on 6 held-out pilots (Split-B),
    including 50 Hz closed-loop SE(3) playback RMSE & velocity MAE (pure PyTorch + NumPy, zero sklearn!).
  - Task 2B (5-Fold Leave-Group-Out Sequence Skill Classifier): classifies Elite (Top 25%) vs
    Ordinary pilots directly from 128-frame 10 Hz flight windows, saving Split-B scores.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

OUT_DIR = Path("/work/out")
G = 9.81
KP_XY, KV_XY, KP_Z, KV_Z = 1.6, 2.4, 4.2, 3.8
MAX_ACC_XY = G * math.tan(math.radians(24.0))


class ResConvBlock(nn.Module):
    def __init__(self, ch: int, k: int = 5, dil: int = 1):
        super().__init__()
        pad = (k - 1) * dil // 2
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dil),
            nn.GELU(),
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dil),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class StickInverterBiGRU(nn.Module):
    def __init__(self, in_ch: int = 8, hid: int = 96, out_ch: int = 3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, hid, 3, padding=1), nn.GELU())
        self.res1 = ResConvBlock(hid, 5, 1)
        self.res2 = ResConvBlock(hid, 5, 2)
        self.gru = nn.GRU(hid, hid, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hid * 2, hid), nn.GELU(), nn.Linear(hid, out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 8)
        h = self.stem(x.transpose(1, 2))
        h = self.res2(self.res1(h)).transpose(1, 2)
        h, _ = self.gru(h)
        # Residual over normalized observed velocity x[:, :, :3]!
        return x[:, :, :3] + self.head(h)


class SeqSkillClassifier(nn.Module):
    def __init__(self, in_ch: int = 11, hid: int = 64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_ch, hid, 5, padding=2), nn.GELU())
        self.res1 = ResConvBlock(hid, 5, 1)
        self.res2 = ResConvBlock(hid, 5, 2)
        self.gru = nn.GRU(hid, hid, num_layers=1, batch_first=True, bidirectional=True)
        self.pool_attn = nn.Linear(hid * 2, 1)
        self.clf = nn.Sequential(nn.Dropout(0.25), nn.Linear(hid * 4, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.res2(self.res1(self.stem(x.transpose(1, 2)))).transpose(1, 2)
        h, _ = self.gru(h)
        w = torch.softmax(self.pool_attn(h), dim=1)
        attn_pool = (w * h).sum(dim=1)
        mean_pool = h.mean(dim=1)
        feat = torch.cat([attn_pool, mean_pool], dim=1)
        return self.clf(feat).squeeze(-1)


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(a) + 1, dtype=np.float64)
    return ranks


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    r = _rankdata(y_score)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0) / (pos.sum() * neg.sum()))


def closed_loop_se3_eval_window(u_cmd: np.ndarray, v_obs: np.ndarray, dt: float = 0.1, substeps: int = 5) -> Tuple[float, float]:
    """Evaluate predicted 128-frame window command through 50 Hz SE(3) loop (zero p_obs leak)."""
    T = u_cmd.shape[0]
    h = dt / float(substeps)
    p_obs = np.zeros((T, 3), dtype=np.float64)
    p_obs[1:] = np.cumsum(0.5 * (v_obs[:-1] + v_obs[1:]) * dt, axis=0)
    p_cmd = np.zeros((T, 3), dtype=np.float64)
    p_cmd[1:] = np.cumsum(u_cmd[:-1] * dt, axis=0)

    px = py = pz = 0.0
    vx, vy, vz = float(v_obs[0, 0]), float(v_obs[0, 1]), float(v_obs[0, 2])
    p_sim = np.zeros((T, 3), dtype=np.float64)
    v_sim = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        p_sim[t] = (px, py, pz)
        v_sim[t] = (vx, vy, vz)
        if t == T - 1:
            break
        pt = p_cmd[t]
        dp = p_cmd[t + 1] - pt
        ut = u_cmd[t]
        du = u_cmd[t + 1] - ut
        for s in range(substeps):
            fr = s / float(substeps)
            ax = KP_XY * (pt[0] + fr * dp[0] - px) + KV_XY * (ut[0] + fr * du[0] - vx)
            ay = KP_XY * (pt[1] + fr * dp[1] - py) + KV_XY * (ut[1] + fr * du[1] - vy)
            az = KP_Z * (pt[2] + fr * dp[2] - pz) + KV_Z * (ut[2] + fr * du[2] - vz)
            ah = math.hypot(ax, ay)
            if ah > MAX_ACC_XY and ah > 1e-9:
                sc = MAX_ACC_XY / ah
                ax *= sc
                ay *= sc
            az = max(-5.0, min(5.5, az))
            vx += ax * h
            vy += ay * h
            vz += az * h
            px += vx * h
            py += vy * h
            pz += vz * h
    pos_rmse = float(np.sqrt(np.mean(np.sum((p_sim - p_obs) ** 2, axis=1))))
    vel_mae = float(np.mean(np.linalg.norm(v_sim - v_obs, axis=1)))
    return pos_rmse, vel_mae


def compute_route_adjusted_labels() -> Tuple[Dict[str, int], Dict[str, float]]:
    d5 = json.loads(Path("/sim/v5_irl/v5_results.json").read_text())
    phi = d5["phi_models"]["T100S"]
    m = pd.read_parquet(OUT_DIR / "t100s_pilot_cohort.parquet")
    cnt = m.groupby("owner_hash")["rid"].count()
    keep_p = cnt[cnt >= 150].index
    m = m[m["owner_hash"].isin(keep_p)].copy()
    d3d = np.hypot(m["d_m"], m["dh_m"])
    ex_p = np.maximum(m["dh_m"] - 0.25 * m["d_m"], 0.0)
    ex_n = np.maximum(-m["dh_m"] - 0.25 * m["d_m"], 0.0)
    tau_ref = phi["tau_0"] + phi["c_d"] * (d3d / 300.0) + phi["c_dhp"] * (ex_p / 100.0) + phi["c_dhn"] * (ex_n / 100.0)
    e_ref = phi["e_0"] + phi["e_d"] * (d3d / 300.0) + phi["e_dhp"] * (np.maximum(m["dh_m"], 0.0) / 100.0) + phi["e_dhn"] * (np.maximum(-m["dh_m"], 0.0) / 100.0)
    laps_ref = np.clip(1480.0 / np.maximum(e_ref, 80.0), 1.5, 8.0)
    yuan_ref_h = (164.48169 * (laps_ref * 72.852 / 1000.0) - 0.79362 * (laps_ref * e_ref / 1000.0) - 18.66) / ((45.0 + laps_ref * tau_ref + 90.0) / 3600.0)
    m["excess_yuan_h"] = m["raw_yuan_per_h"] - yuan_ref_h - 35.0 * m["low_soc_viol"]
    pa = m[m["split"] == "A"].groupby("owner_hash")["excess_yuan_h"].median()
    q75 = float(np.percentile(pa.values, 75))
    y_map = {k: int(v >= q75) for k, v in pa.items()}
    ex_map = {k: float(v) for k, v in pa.items()}
    return y_map, ex_map


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    data = np.load(OUT_DIR / "seq_windows_2100.npz", allow_pickle=True)
    X = data["X"].astype(np.float32)  # (N, 128, 8)
    Y = data["Y"].astype(np.float32)  # (N, 128, 3)
    owners = data["owner_hash"].astype(str)
    splits = data["split"].astype(str)
    rids = data["rid"].astype(str)
    uniq_pilots = sorted(np.unique(owners).tolist())
    print(f"Loaded {len(X)} windows across {len(uniq_pilots)} pilots | shape X={X.shape}, Y={Y.shape}", flush=True)

    # ---- TASK 2A: M3_BiGRU_StickInverter (zero-shot on 6 held-out pilots Split-B) ----
    y_map, ex_map = compute_route_adjusted_labels()
    sorted_by_skill = sorted(uniq_pilots, key=lambda p: ex_map.get(p, 0.0), reverse=True)
    # Hold out 6 pilots spanning Top, Upper-Mid, Lower-Mid, Bottom (include Yu? Wait keep Yu in test to test zero-shot on elite #1!)
    test_pilots = [
        sorted_by_skill[0],   # #1 (Yu)
        sorted_by_skill[5],   # Elite/Upper
        sorted_by_skill[11],  # Upper-Mid
        sorted_by_skill[17],  # Mid
        sorted_by_skill[23],  # Lower-Mid
        sorted_by_skill[28],  # Bottom
    ]
    test_set = set(test_pilots)
    tr_mask = (~np.isin(owners, test_pilots)) & (splits == "A")
    val_mask = (~np.isin(owners, test_pilots)) & (splits == "B")
    te_mask = np.isin(owners, test_pilots) & (splits == "B")
    print(f"Task 2A StickInverter split: train={tr_mask.sum()} (24p A), val={val_mask.sum()} (24p B), test_unseen={te_mask.sum()} (6p B)", flush=True)

    tr_ds = TensorDataset(torch.from_numpy(X[tr_mask]), torch.from_numpy(Y[tr_mask]))
    tr_dl = DataLoader(tr_ds, batch_size=64, shuffle=True, drop_last=False)
    val_X = torch.from_numpy(X[val_mask]).to(device)
    val_Y = torch.from_numpy(Y[val_mask]).to(device)
    te_X = torch.from_numpy(X[te_mask]).to(device)
    te_Y = Y[te_mask]

    model = StickInverterBiGRU(in_ch=8, hid=96, out_ch=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28)

    t0 = time.time()
    best_val = 1e9
    best_state = None
    for ep in range(1, 29):
        model.train()
        for bx, by in tr_dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            pred = model(bx)
            # MSE + jerk smoothness matching
            d2p = pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]
            d2y = by[:, 2:] - 2 * by[:, 1:-1] + by[:, :-2]
            loss = nn.functional.mse_loss(pred, by) + 0.15 * nn.functional.mse_loss(d2p, d2y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vp = model(val_X)
            vloss = float(nn.functional.mse_loss(vp, val_Y).item())
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 7, 14, 21, 28):
            print(f"  [2A] ep {ep:02d}/28 val_mse={vloss:.6f} elapsed={time.time()-t0:.1f}s", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    # Timing inference (warm-up + timed batches)
    with torch.no_grad():
        _ = model(te_X[:32])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ti0 = time.perf_counter()
        te_pred = model(te_X).cpu().numpy()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_total_ms = (time.perf_counter() - ti0) * 1000.0
    infer_ms_per_win = infer_total_ms / max(len(te_X), 1)

    # Stick prediction R^2 & MAE (in m/s)
    pred_ms = te_pred * 12.0
    true_ms = te_Y * 12.0
    stick_mae = float(np.mean(np.abs(pred_ms - true_ms)))
    stick_r2 = float(1.0 - np.sum((pred_ms - true_ms) ** 2) / (np.sum((true_ms - true_ms.mean(axis=(0, 1), keepdims=True)) ** 2) + 1e-9))

    # Closed-loop 50 Hz SE(3) validation on unseen test windows (compare M3 BiGRU vs M2 Adjoint target vs M1 Naive)
    te_X_np = X[te_mask]
    m3_rmses, m3_vmaes, m2_rmses, m2_vmaes, m1_rmses, m1_vmaes = [], [], [], [], [], []
    eval_n = min(len(te_X_np), 200)
    for i in range(eval_n):
        v_obs_i = te_X_np[i, :, :3].astype(np.float64) * 12.0
        pr3, vm3 = closed_loop_se3_eval_window(pred_ms[i].astype(np.float64), v_obs_i)
        pr2, vm2 = closed_loop_se3_eval_window(true_ms[i].astype(np.float64), v_obs_i)
        pr1, vm1 = closed_loop_se3_eval_window(v_obs_i, v_obs_i)
        m3_rmses.append(pr3); m3_vmaes.append(vm3)
        m2_rmses.append(pr2); m2_vmaes.append(vm2)
        m1_rmses.append(pr1); m1_vmaes.append(vm1)

    torch.save(best_state, OUT_DIR / "bigru_stick_inverter.pt")
    metrics_2a = {
        "n_params": int(n_params),
        "train_windows": int(tr_mask.sum()),
        "val_windows": int(val_mask.sum()),
        "test_unseen_windows": int(te_mask.sum()),
        "test_unseen_pilots": test_pilots,
        "train_time_s": round(time.time() - t0, 2),
        "infer_ms_per_window": round(infer_ms_per_win, 4),
        "stick_mae_ms": round(stick_mae, 4),
        "stick_r2": round(stick_r2, 5),
        "eval_n_windows": int(eval_n),
        "m1_naive_pos_rmse_m": round(float(np.mean(m1_rmses)), 4),
        "m1_naive_vel_mae_ms": round(float(np.mean(m1_vmaes)), 4),
        "m2_adjoint_pos_rmse_m": round(float(np.mean(m2_rmses)), 4),
        "m2_adjoint_vel_mae_ms": round(float(np.mean(m2_vmaes)), 4),
        "m3_bigru_pos_rmse_m": round(float(np.mean(m3_rmses)), 4),
        "m3_bigru_vel_mae_ms": round(float(np.mean(m3_vmaes)), 4),
    }
    print(f"[2A DONE] {json.dumps(metrics_2a, indent=2)}", flush=True)

    # ---- TASK 2B: 5-Fold Leave-Group-Out Sequence Skill Classifier (Elite Top25% vs Rest) ----
    # Concatenate X (8ch) + Y_opt_stick (3ch) = 11ch full 10 Hz observed + inverted stick sequence!
    X11 = np.concatenate([X, Y], axis=2).astype(np.float32)  # (N, 128, 11)
    y_win = np.array([y_map.get(p, 0) for p in owners], dtype=np.float32)

    # Stratified 5-fold across pilots
    pos_p = [p for p in uniq_pilots if y_map.get(p, 0) == 1]
    neg_p = [p for p in uniq_pilots if y_map.get(p, 0) == 0]
    rng = np.random.default_rng(42)
    rng.shuffle(pos_p); rng.shuffle(neg_p)
    folds = [[] for _ in range(5)]
    for i, p in enumerate(pos_p):
        folds[i % 5].append(p)
    for i, p in enumerate(neg_p):
        folds[i % 5].append(p)

    win_scores_b = np.full(len(X11), np.nan, dtype=np.float64)
    t2 = time.time()
    for fi, f_pilots in enumerate(folds):
        f_set = set(f_pilots)
        tr_m = (~np.isin(owners, f_pilots)) & (splits == "A")
        te_m = np.isin(owners, f_pilots) & (splits == "B")
        if tr_m.sum() < 50 or te_m.sum() < 10:
            continue
        pos_rate = float(y_win[tr_m].mean())
        pos_w = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-4)], device=device)
        clf = SeqSkillClassifier(in_ch=11, hid=64).to(device)
        opt_c = torch.optim.AdamW(clf.parameters(), lr=1.5e-3, weight_decay=5e-3)
        ds = TensorDataset(torch.from_numpy(X11[tr_m]), torch.from_numpy(y_win[tr_m]))
        dl = DataLoader(ds, batch_size=64, shuffle=True)
        for ep in range(18):
            clf.train()
            for bx, by in dl:
                bx, by = bx.to(device), by.to(device)
                # Mild Gaussian jitter augmentation for generalization
                bx = bx + 0.01 * torch.randn_like(bx)
                opt_c.zero_grad()
                logits = clf(bx)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, by, pos_weight=pos_w)
                loss.backward()
                opt_c.step()
        clf.eval()
        with torch.no_grad():
            te_t = torch.from_numpy(X11[te_m]).to(device)
            probs = torch.sigmoid(clf(te_t)).cpu().numpy()
            win_scores_b[te_m] = probs
        print(f"  [2B] fold {fi+1}/5 done (test_pilots={len(f_pilots)}, test_wins={te_m.sum()}, auc={roc_auc(y_win[te_m], probs):.3f})", flush=True)

    # Aggregate window scores to per-flight Split-B scores
    df_win = pd.DataFrame({
        "rid": rids,
        "owner_hash": owners,
        "split": splits,
        "bigru_seq_score": win_scores_b,
        "y_elite": y_win.astype(int),
    })
    df_b = df_win[df_win["split"] == "B"].dropna(subset=["bigru_seq_score"])
    flight_scores = df_b.groupby(["rid", "owner_hash"], as_index=False).agg(
        bigru_seq_score=("bigru_seq_score", "mean"),
        y_elite=("y_elite", "first"),
    )
    flight_scores.to_csv(OUT_DIR / "bigru_splitB_scores.csv", index=False)
    auc_win = roc_auc(df_b["y_elite"].to_numpy(), df_b["bigru_seq_score"].to_numpy())
    auc_flt = roc_auc(flight_scores["y_elite"].to_numpy(), flight_scores["bigru_seq_score"].to_numpy())
    metrics_2a["task2b_time_s"] = round(time.time() - t2, 2)
    metrics_2a["task2b_splitB_window_auc_top25_vs_all"] = round(auc_win, 4)
    metrics_2a["task2b_splitB_flight_auc_top25_vs_all"] = round(auc_flt, 4)

    (OUT_DIR / "bigru_stick_metrics.json").write_text(json.dumps(metrics_2a, indent=2, ensure_ascii=False))
    print(f"[2B DONE] Split-B OOF Window AUC={auc_win:.4f} | Flight AUC={auc_flt:.4f} | Saved bigru_splitB_scores.csv ({len(flight_scores)} flights)", flush=True)


if __name__ == "__main__":
    main()
