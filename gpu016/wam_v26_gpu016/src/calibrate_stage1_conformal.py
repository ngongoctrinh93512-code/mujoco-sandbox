import json, sys, torch, numpy as np
from pathlib import Path
sys.path.insert(0, "/wam/src")
from train_eval_stage1_v26_v3 import UnseenObstacleWAM, load_data

_, val_ds = load_data()
ck = torch.load("/wam/out/stage1_v3/M1_WAM_Full17f/state.pt", map_location="cpu", weights_only=False)
model = UnseenObstacleWAM(arm="M1_WAM_Full17f", device="cuda:0")
model.load_state_dict(ck["state_dict"], strict=True)
model.eval()

n = len(val_ds["max_obs"])
preds = np.zeros(n, dtype=np.float64)
bs = 64
with torch.no_grad():
    for i in range(0, n, bs):
        j = min(i + bs, n)
        r1 = val_ds["rgb1"][i:j].cuda()
        h5 = val_ds["hist5"][i:j].cuda()
        ego = val_ds["ego"][i:j].cuda()
        act = val_ds["act16"][i:j].cuda()
        _, yf = model.predict_future(r1, h5, True, ego, act)
        ro = model.risk_head(yf)
        preds[i:j] = (ro["risk3"][:, 1] * 10.0).cpu().numpy()

trues = val_ds["max_obs"].cpu().numpy().astype(np.float64)
res = trues - preds  # positive => true obstacle is taller than predicted (under-prediction error)
out = {
    "source": "Stage 1 held-out validation set (15 future dates, 0 overlap with Gate 4)",
    "n_val": int(len(res)),
    "mae_m": round(float(np.mean(np.abs(res))), 3),
    "bias_mean_m": round(float(np.mean(res)), 3),
    "std_m": round(float(np.std(res)), 3),
    "q80_under_m": round(float(np.quantile(res, 0.80)), 3),
    "q85_under_m": round(float(np.quantile(res, 0.85)), 3),
    "q90_under_m": round(float(np.quantile(res, 0.90)), 3),
    "q95_under_m": round(float(np.quantile(res, 0.95)), 3),
    "q975_under_m": round(float(np.quantile(res, 0.975)), 3),
    "abs_q90_m": round(float(np.quantile(np.abs(res), 0.90)), 3),
    "abs_q95_m": round(float(np.quantile(np.abs(res), 0.95)), 3),
}
Path("/wam/out/stage1_v3/M1_WAM_Full17f/conformal_calibration.json").write_text(json.dumps(out, indent=2) + "\n")
print("CONFORMAL_CAL", json.dumps(out), flush=True)
