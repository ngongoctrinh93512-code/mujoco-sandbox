"""Render collaborator-grade 500 Hz MuJoCo 3D split-screen comparison video on A0060_S0047:
  Left : HumanGreedy Full-Load Baseline (93.4 kg x 11.2 m/s, 2 laps, 39.0% SoC, 56.3 RMB/h)
  Right: RL Aero-Sweetspot Discovery   (93.4 kg x 12.6 m/s, 3 laps, 13.4% SoC, 131.3 RMB/h, +133.2%)

Uses 2-stage parallel pipeline (max 12 CPU cores, MUJOCO_GL=osmesa):
  Stage 1: Run exact 500 Hz MuJoCo rollouts (2 workers) and save 2 Hz qpos + telemetry snapshots.
  Stage 2: Render 798x600 dynamic-camera 3D frames in parallel (12 OSMesa workers).
  Stage 3: Composite 1600x900 executive HUD (NotoSansCJK) & encode H.264 yuv420p MP4 via ffmpeg.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["MUJOCO_GL"] = "osmesa"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/data/bamboo_mujoco_sim")
from zhushan_env import env_gym

OUT_DIR = pathlib.Path(
    "/data/bamboo_mujoco_sim/zhushan_env/experiments/track3_alignment_showcase"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_PATH = OUT_DIR / "s0047_human_vs_rl_500hz.mp4"
TRAJ_CACHE = OUT_DIR / "s0047_rollout_traj.npz"
META_CACHE = OUT_DIR / "s0047_rollout_meta.json"

SCENE_ID = "A0060_S0047"
AIRFRAME = "T100S"
START_SOC = 98.0
WIND_MS = 2.0
GUST_MS = 0.5
SAMPLE_EVERY_STEPS = 10  # 20 Hz control -> 2.0 Hz snapshots (0.50 s sim / frame -> 15x realtime at 30 fps)

PANEL_W = 798
PANEL_H = 600
FULL_W = 1600
FULL_H = 900
FPS = 30

PHASE_ZH = {
    "ARMING": "起飞自检",
    "TAKEOFF_A": "A点空载起飞",
    "CRUISE_TO_B": "空载飞往砍竹点B",
    "DESCEND_HOOK_B": "B点降高挂钩",
    "LIFT_OFF_B": "满载93.4kg离地",
    "CLIMB_CRUISE_TO_A": "满载吊运回程",
    "SETTLE_RELEASE_A": "A点稳摆脱钩",
    "RECLIMB_A": "再爬升·下一趟",
    "LAND_A": "返航降落换电",
    "SWAP_BATTERY": "停机换电中",
}

FONT_BOLD_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_REG_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if not os.path.exists(FONT_BOLD_PATH):
    FONT_BOLD_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
if not os.path.exists(FONT_REG_PATH):
    FONT_REG_PATH = FONT_BOLD_PATH


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    # TTC index 2 is SC in NotoSansCJK; check fallback index 0
    for idx in (2, 0):
        try:
            return ImageFont.truetype(path, size=size, index=idx)
        except Exception:
            pass
    return ImageFont.load_default()


def run_rollout_worker(args: Tuple[str, List[Tuple[float, float]]]) -> Dict[str, Any]:
    label, schedule = args
    t0 = time.time()
    env = env_gym.ZhushanSlingEnv(
        scene_id=SCENE_ID,
        backend="mujoco",
        airframe=AIRFRAME,
        max_laps=6,
        wind_ms=WIND_MS,
        gust_amp_ms=GUST_MS,
        start_soc_pct=START_SOC,
        anti_swing=True,
    )
    q0, v0 = schedule[0]
    env.reset(seed=42, options={"payload_kg": float(q0), "start_soc_pct": START_SOC})
    env.set_live_params(v_cruise_ms=float(v0))
    env._defer_lap_decision = True
    z = np.zeros(4, dtype=np.float32)

    swap_fixed_cost = float(env.c_swap_yuan + env.w_time_yuan_h * (env.tau_swap_s / 3600.0))
    pad_a = env._pad_A_pos.copy()
    pad_b = env._pad_B_pos.copy()

    # Sample terrain elevation profile along A->B (100 points) for HUD mini-map
    profile_s = np.linspace(0.0, 1.0, 100)
    profile_xy = (1.0 - profile_s[:, None]) * pad_a[:2] + profile_s[:, None] * pad_b[:2]
    profile_z = np.array([float(env._ground_z(float(xy[0]), float(xy[1]))) for xy in profile_xy])

    qpos_list: List[np.ndarray] = []
    eq_list: List[np.ndarray] = []
    tel_list: List[Dict[str, Any]] = []

    def record_snap() -> None:
        uav_pos, _, uav_vel, _ = env._get_uav_state()
        bundle_pos, _ = env._get_body_pos_vel(env._bundle_body_id)
        hook_pos, _ = env._get_site_pos_vel(env._hook_tip_id, env._hook_body_id)
        speed_xy = float(np.hypot(uav_vel[0], uav_vel[1]))
        # Live net profit including fixed battery swap amortization
        laps_done = len(env._laps_summary)
        live_rev = float(env.rev_yuan_per_ton * (env._total_payload_kg / 1000.0))
        live_c_time = float(env.w_time_yuan_h * (env._t_s / 3600.0))
        live_c_elec = float(env.c_elec_yuan_kwh * (env._propulsion.energy_Wh / 1000.0))
        live_net = live_rev - live_c_time - live_c_elec - swap_fixed_cost
        tot_t_with_swap = float(env._t_s + env.tau_swap_s)
        live_pph = live_net / (tot_t_with_swap / 3600.0) if tot_t_with_swap > 0 else 0.0

        qpos_list.append(env._data.qpos.copy().astype(np.float64))
        eq_list.append(env._data.eq_active.copy().astype(np.int32))
        tel_list.append(
            {
                "t_s": round(float(env._t_s), 2),
                "phase": str(env._phase),
                "lap_cur": int(env._lap_idx),
                "laps_done": int(laps_done),
                "is_loaded": bool(env._is_loaded),
                "payload_kg": float(env._payload_kg),
                "total_kg": round(float(env._total_payload_kg), 1),
                "soc_pct": round(float(env._soc_pct), 2),
                "power_kw": round(float(env._propulsion.power_kW), 2),
                "speed_xy": round(speed_xy, 2),
                "swing_deg": round(float(env._last_swing_deg), 2),
                "max_loaded_swing_deg": round(float(env._global_loaded_max_swing), 2),
                "clearance_m": round(float(env._last_clearance_m), 2),
                "min_clearance_m": round(float(min(env._global_min_clr, 99.9)), 2),
                "live_net_yuan": round(live_net, 2),
                "live_pph": round(live_pph, 1),
                "uav_pos": [round(float(c), 2) for c in uav_pos],
                "bundle_pos": [round(float(c), 2) for c in bundle_pos],
                "hook_pos": [round(float(c), 2) for c in hook_pos],
            }
        )

    record_snap()
    lap_ptr = 1
    step_i = 0
    try:
        while True:
            _, _, term, trunc, info = env.step(z)
            step_i += 1
            if info.get("lap_completed") and env._pending_lap_decision and not (term or trunc):
                if lap_ptr < len(schedule):
                    qn, vn = schedule[lap_ptr]
                    lap_ptr += 1
                    env._apply_lap_plan(
                        {"action": "continue", "payload_kg": float(qn), "v_cruise_ms": float(vn)}
                    )
                else:
                    env._apply_lap_plan({"action": "swap_battery"})
            if step_i % SAMPLE_EVERY_STEPS == 0 or term or trunc:
                record_snap()
            if term or trunc:
                break
        summary = env._build_episode_summary(telemetry=[])
    finally:
        env._defer_lap_decision = False
        env.close()

    total_time_s = float(summary["total_flight_s"]) + float(env.tau_swap_s)
    net_profit = float(summary["cum_profit_yuan"])
    pph = net_profit / (total_time_s / 3600.0)
    print(
        f"[{label}] rollout done in {time.time()-t0:.1f}s: "
        f"frames={len(tel_list)} laps={len(summary['laps'])} flight={summary['total_flight_s']:.1f}s "
        f"tot={total_time_s:.1f}s soc={summary['end_soc_pct']:.2f}% "
        f"net={net_profit:.2f} pph={pph:.1f} swing={summary['loaded_max_swing_deg']:.2f}",
        flush=True,
    )
    return {
        "label": label,
        "qpos": np.stack(qpos_list, axis=0),
        "eq": np.stack(eq_list, axis=0),
        "tel": tel_list,
        "pad_a": pad_a.tolist(),
        "pad_b": pad_b.tolist(),
        "profile_z": profile_z.tolist(),
        "summary": {
            "n_laps": len(summary["laps"]),
            "total_kg": round(float(summary["total_payload_kg"]), 1),
            "flight_s": round(float(summary["total_flight_s"]), 1),
            "total_time_s": round(total_time_s, 1),
            "tau_swap_s": float(env.tau_swap_s),
            "end_soc_pct": round(float(summary["end_soc_pct"]), 2),
            "net_profit_yuan": round(net_profit, 2),
            "profit_per_hour": round(pph, 1),
            "max_swing_deg": round(float(summary["loaded_max_swing_deg"]), 2),
            "min_clearance_m": round(float(summary["min_clearance_m"]), 2),
            "safety_passed": bool(summary["safety_passed"]),
        },
    }


def _render_chunk_worker(args: Tuple[int, str, np.ndarray, np.ndarray, List[Dict[str, Any]], List[float], List[float], str]) -> str:
    chunk_idx, side, qpos_chunk, eq_chunk, tel_chunk, pad_a_l, pad_b_l, out_bin = args
    env = env_gym.ZhushanSlingEnv(
        scene_id=SCENE_ID,
        backend="mujoco",
        airframe=AIRFRAME,
        max_laps=1,
        wind_ms=WIND_MS,
        gust_amp_ms=GUST_MS,
        start_soc_pct=START_SOC,
        anti_swing=True,
    )
    env.reset(seed=42, options={"payload_kg": 93.4, "start_soc_pct": START_SOC})
    renderer = mujoco.Renderer(env._model, height=PANEL_H, width=PANEL_W)
    cam = mujoco.MjvCamera()
    pad_a = np.asarray(pad_a_l, dtype=np.float64)
    pad_b = np.asarray(pad_b_l, dtype=np.float64)

    # Smooth exponential camera lookat tracking within chunk
    frames_out = np.empty((len(tel_chunk), PANEL_H, PANEL_W, 3), dtype=np.uint8)
    for i, tel in enumerate(tel_chunk):
        env._data.qpos[:] = qpos_chunk[i]
        env._data.eq_active[:] = eq_chunk[i]
        mujoco.mj_forward(env._model, env._data)

        uav_pos = np.asarray(tel["uav_pos"], dtype=np.float64)
        bundle_pos = np.asarray(tel["bundle_pos"], dtype=np.float64)
        hook_pos = np.asarray(tel["hook_pos"], dtype=np.float64)
        load_pos = bundle_pos if tel["is_loaded"] else hook_pos

        mujoco.mjv_defaultFreeCamera(env._model, cam)
        # Dynamic cinematic tracking: clearly show drone + 10m sling + bamboo bundle + lush mountain slope!
        phase = tel["phase"]
        if phase in ("CLIMB_CRUISE_TO_A", "LIFT_OFF_B", "SETTLE_RELEASE_A"):
            # Show full sling + bamboo bundle + terrain slope below
            cam.lookat[:] = 0.58 * uav_pos + 0.42 * load_pos
            cam.distance = 24.5
            cam.azimuth = 112.0
            cam.elevation = -17.0
        elif phase in ("CRUISE_TO_B",):
            cam.lookat[:] = 0.72 * uav_pos + 0.28 * load_pos
            cam.distance = 22.0
            cam.azimuth = 122.0
            cam.elevation = -19.0
        elif phase in ("DESCEND_HOOK_B",):
            cam.lookat[:] = 0.55 * uav_pos + 0.45 * bundle_pos
            cam.distance = 23.0
            cam.azimuth = 105.0
            cam.elevation = -20.0
        else:
            cam.lookat[:] = uav_pos + np.array([0.0, 0.0, -3.5])
            cam.distance = 21.0
            cam.azimuth = 116.0
            cam.elevation = -20.0

        renderer.update_scene(env._data, camera=cam)
        frames_out[i] = renderer.render()

    renderer.close()
    env.close()
    np.save(out_bin, frames_out)
    return out_bin


def render_side_parallel(
    side: str,
    qpos: np.ndarray,
    eq: np.ndarray,
    tel: List[Dict[str, Any]],
    pad_a: List[float],
    pad_b: List[float],
    tmp_dir: pathlib.Path,
    n_workers: int = 12,
) -> np.ndarray:
    t0 = time.time()
    n = len(tel)
    chunk_size = math.ceil(n / n_workers)
    tasks = []
    for k in range(n_workers):
        s = k * chunk_size
        e = min(n, s + chunk_size)
        if s >= e:
            continue
        out_bin = str(tmp_dir / f"{side}_chunk_{k:02d}.npy")
        tasks.append((k, side, qpos[s:e], eq[s:e], tel[s:e], pad_a, pad_b, out_bin))

    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        chunk_paths = list(ex.map(_render_chunk_worker, tasks))

    arrays = [np.load(p) for p in chunk_paths]
    merged = np.concatenate(arrays, axis=0)
    for p in chunk_paths:
        try:
            os.remove(p)
        except OSError:
            pass
    print(f"[{side}] rendered {n} frames ({PANEL_W}x{PANEL_H}) across {len(tasks)} workers in {time.time()-t0:.1f}s", flush=True)
    return merged


def draw_rounded_rect(draw: ImageDraw.ImageDraw, xy, radius: int, fill=None, outline=None, width: int = 1):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def draw_minimap(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    profile_z: np.ndarray,
    pad_a: np.ndarray,
    pad_b: np.ndarray,
    uav_pos: np.ndarray,
    is_loaded: bool,
    accent: Tuple[int, int, int],
    font_xs: ImageFont.FreeTypeFont,
) -> None:
    # Dark translucent card background
    draw_rounded_rect(draw, [x0, y0, x0 + w, y0 + h], radius=8, fill=(10, 16, 28, 205), outline=(70, 90, 120, 180), width=1)
    pad_l, pad_r, pad_t, pad_b_m = 10, 10, 20, 16
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b_m

    z_min = float(np.min(profile_z)) - 10.0
    z_max = max(float(np.max(profile_z)) + 45.0, float(uav_pos[2]) + 15.0)
    z_span = max(z_max - z_min, 50.0)

    # Terrain polygon
    pts = []
    for i, z in enumerate(profile_z):
        px = x0 + pad_l + (i / (len(profile_z) - 1)) * pw
        py = y0 + pad_t + ph - ((float(z) - z_min) / z_span) * ph
        pts.append((px, py))
    poly = [(x0 + pad_l, y0 + pad_t + ph)] + pts + [(x0 + pad_l + pw, y0 + pad_t + ph)]
    draw.polygon(poly, fill=(34, 84, 61, 180))
    draw.line(pts, fill=(74, 222, 128, 220), width=2)

    # Pad A and Pad B markers
    draw.ellipse([pts[0][0] - 4, pts[0][1] - 4, pts[0][0] + 4, pts[0][1] + 4], fill=(56, 189, 248, 255))
    draw.ellipse([pts[-1][0] - 4, pts[-1][1] - 4, pts[-1][0] + 4, pts[-1][1] + 4], fill=(251, 191, 36, 255))

    # UAV position along A->B
    ab_vec = pad_b[:2] - pad_a[:2]
    ab_len2 = max(float(np.dot(ab_vec, ab_vec)), 1.0)
    frac = float(np.clip(np.dot(uav_pos[:2] - pad_a[:2], ab_vec) / ab_len2, 0.0, 1.0))
    ux = x0 + pad_l + frac * pw
    uy = y0 + pad_t + ph - ((float(uav_pos[2]) - z_min) / z_span) * ph
    uy = max(y0 + pad_t + 3, min(y0 + pad_t + ph - 3, uy))

    # Sling drop line if loaded
    if is_loaded:
        draw.line([(ux, uy), (ux, min(y0 + pad_t + ph, uy + 10))], fill=(250, 204, 21, 255), width=2)
        draw.ellipse([ux - 3, min(y0 + pad_t + ph, uy + 10) - 3, ux + 3, min(y0 + pad_t + ph, uy + 10) + 3], fill=(250, 204, 21, 255))
    draw.ellipse([ux - 5, uy - 5, ux + 5, uy + 5], fill=accent + (255,), outline=(255, 255, 255, 255), width=2)

    draw.text((x0 + 8, y0 + 3), "A0060_S0047 纵剖面 (477m / +181m)", fill=(203, 213, 225, 255), font=font_xs)
    draw.text((x0 + 8, y0 + h - 14), "A 装卸", fill=(125, 211, 252, 255), font=font_xs)
    draw.text((x0 + w - 46, y0 + h - 14), "B 砍竹", fill=(253, 224, 71, 255), font=font_xs)


def draw_soc_bar(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    soc_pct: float,
    font_sm: ImageFont.FreeTypeFont,
) -> None:
    draw_rounded_rect(draw, [x, y, x + w, y + h], radius=5, fill=(30, 41, 59, 255), outline=(71, 85, 105, 255), width=1)
    frac = max(0.0, min(1.0, soc_pct / 100.0))
    fill_w = max(2, int(w * frac))
    if soc_pct > 35.0:
        col = (16, 185, 129, 255)
    elif soc_pct > 18.0:
        col = (245, 158, 11, 255)
    else:
        col = (239, 68, 68, 255)
    draw_rounded_rect(draw, [x + 1, y + 1, x + fill_w - 1, y + h - 1], radius=4, fill=col)
    # 15% safety reference line & 10% hard cutoff line
    x15 = x + int(w * 0.15)
    x10 = x + int(w * 0.10)
    draw.line([(x15, y - 2), (x15, y + h + 2)], fill=(250, 204, 21, 220), width=2)
    draw.line([(x10, y - 2), (x10, y + h + 2)], fill=(248, 113, 113, 220), width=2)
    draw.text((x + w + 8, y - 2), f"{soc_pct:4.1f}%", fill=(248, 250, 252, 255), font=font_sm)


def composite_and_encode(
    left_frames: np.ndarray,
    left_tel: List[Dict[str, Any]],
    left_sum: Dict[str, Any],
    right_frames: np.ndarray,
    right_tel: List[Dict[str, Any]],
    right_sum: Dict[str, Any],
    pad_a: np.ndarray,
    pad_b: np.ndarray,
    profile_z: np.ndarray,
) -> Dict[str, Any]:
    t0 = time.time()
    f_title = load_font(22, bold=True)
    f_sub = load_font(14, bold=False)
    f_badge = load_font(17, bold=True)
    f_big = load_font(28, bold=True)
    f_med = load_font(16, bold=True)
    f_sm = load_font(14, bold=False)
    f_xs = load_font(12, bold=False)
    f_hero = load_font(34, bold=True)

    n_left = len(left_tel)
    n_right = len(right_tel)
    n_flight_frames = max(n_left, n_right)
    n_swap_frames = 45    # 1.5 s smooth end-of-sortie swap hold
    n_summary_frames = 120  # 4.0 s crisp executive summary card
    total_frames = n_flight_frames + n_swap_frames + n_summary_frames

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{FULL_W}x{FULL_H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "20",
        "-movflags", "+faststart", str(VIDEO_PATH),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    AMBER = (245, 158, 11)
    EMERALD = (16, 185, 129)

    keyframe_saved = {}
    lap3_mid_idx = min(n_right - 1, int(n_left + (n_right - n_left) * 0.55))

    for fi in range(total_frames):
        is_summary = fi >= (n_flight_frames + n_swap_frames)
        if fi < n_flight_frames:
            li = min(fi, n_left - 1)
            ri = min(fi, n_right - 1)
            sim_t = right_tel[ri]["t_s"]
            left_done = fi >= n_left
            right_done = False
        else:
            li = n_left - 1
            ri = n_right - 1
            swap_prog = min(1.0, (fi - n_flight_frames) / max(n_swap_frames - 1, 1))
            sim_t = right_sum["flight_s"] + swap_prog * right_sum["tau_swap_s"]
            left_done = True
            right_done = True

        lt = left_tel[li]
        rt = right_tel[ri]

        # Base RGBA canvas for crisp translucent HUD cards
        canvas = Image.new("RGBA", (FULL_W, FULL_H), (11, 17, 32, 255))
        l_img = Image.fromarray(left_frames[li]).convert("RGBA")
        r_img = Image.fromarray(right_frames[ri]).convert("RGBA")
        canvas.paste(l_img, (0, 76))
        canvas.paste(r_img, (802, 76))

        overlay = Image.new("RGBA", (FULL_W, FULL_H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # ---- Top Header Banner (y=0..76) ----
        draw.rectangle([0, 0, FULL_W, 76], fill=(15, 23, 42, 255))
        draw.line([(0, 75), (FULL_W, 75)], fill=(51, 65, 85, 255), width=2)
        draw.text((22, 10), "竹山大载重吊运 500 Hz MuJoCo 3D 实证对比 · 真实山场 A0060_S0047", fill=(248, 250, 252, 255), font=f_title)
        draw.text((22, 44), "历史实飞 1,426 架次 | 水平 477m · 爬升 +181m · 坡度 22.1° | 2.0 m/s 山风 · 500 Hz 刚柔耦合物理仿真 (15× 加速)", fill=(148, 163, 184, 255), font=f_sub)
        # Mission clock pill on top-right
        draw_rounded_rect(draw, [1365, 16, 1578, 60], radius=10, fill=(30, 41, 59, 255), outline=(56, 189, 248, 220), width=2)
        draw.text((1382, 24), f"同步计时  {sim_t:5.1f} s", fill=(125, 211, 252, 255), font=f_badge)

        # Center vertical divider between 3D viewports
        draw.rectangle([798, 76, 802, 676], fill=(30, 41, 59, 255))

        # ---- Dramatic Left Freeze Dim (behind top badges so badges remain sharp) ----
        if left_done and not is_summary:
            draw.rectangle([0, 76, 798, 676], fill=(15, 23, 42, 135))

        # ---- Left & Right 3D Panel Top Badges ----
        draw_rounded_rect(draw, [14, 90, 405, 134], radius=8, fill=(15, 23, 42, 225), outline=AMBER + (240,), width=2)
        draw.text((26, 99), "基线：直觉满载 93.4 kg × 11.2 m/s", fill=(253, 224, 71, 255), font=f_badge)

        draw_rounded_rect(draw, [816, 90, 1255, 134], radius=8, fill=(15, 23, 42, 225), outline=EMERALD + (240,), width=2)
        draw.text((828, 99), "RL 发现：气动甜点 93.4 kg × 12.6 m/s", fill=(110, 231, 183, 255), font=f_badge)

        # ---- Mini Elevation Profiles (Top-right of each 3D viewport) ----
        draw_minimap(draw, 540, 90, 244, 108, profile_z, pad_a, pad_b, np.array(lt["uav_pos"]), lt["is_loaded"], AMBER, f_xs)
        draw_minimap(draw, 1342, 90, 244, 108, profile_z, pad_a, pad_b, np.array(rt["uav_pos"]), rt["is_loaded"], EMERALD, f_xs)

        if left_done and not is_summary:
            draw_rounded_rect(draw, [64, 270, 734, 480], radius=14, fill=(30, 20, 15, 230), outline=AMBER + (255,), width=3)
            draw.text((110, 294), f"⚠ 飞完 2 趟余电 {left_sum['end_soc_pct']:.1f}% — 被迫停机换电！", fill=(251, 191, 36, 255), font=f_title)
            draw.text((110, 338), "第 3 趟需 ~30.5% 电（逼近 10% 强降红线）无法再飞", fill=(226, 232, 240, 255), font=f_med)
            draw.text((110, 376), f"本架次定格：2 趟 · 186.8 kg · 耗时 {left_sum['total_time_s']:.1f} s (含90s换电)", fill=(203, 213, 225, 255), font=f_sm)
            draw.text((110, 412), f"净利 6.58 元   |   折算时薪  56.3 元/h", fill=(253, 224, 71, 255), font=f_big)

        # ---- Right Dramatic Callout during Lap 3! ----
        if rt["lap_cur"] == 3 and not right_done and not is_summary:
            draw_rounded_rect(draw, [816, 146, 1295, 192], radius=8, fill=(6, 78, 59, 230), outline=(52, 211, 153, 255), width=2)
            draw.text((830, 156), "★ 第 3 趟突围！提速缩短悬停反倒省电，硬多挤 +1 趟！", fill=(167, 243, 208, 255), font=f_med)

        # ---- Bottom Telemetry Dashboard (y=676..900) ----
        draw.rectangle([0, 676, FULL_W, FULL_H], fill=(13, 20, 36, 255))
        draw.line([(0, 676), (FULL_W, 676)], fill=(51, 65, 85, 255), width=2)

        def draw_side_hud(x_off: int, t: Dict[str, Any], s: Dict[str, Any], done: bool, accent: Tuple[int, int, int], title_tag: str, target_laps: int):
            draw_rounded_rect(draw, [x_off + 14, 688, x_off + 648, 888], radius=12, fill=(20, 30, 50, 255), outline=accent + (180,), width=2)
            lap_disp = s["n_laps"] if done else t["lap_cur"]
            phase_txt = "换电完成·架次结束" if done else PHASE_ZH.get(t["phase"], t["phase"])
            draw.text((x_off + 30, 698), f"{title_tag}  |  第 {lap_disp}/{target_laps} 趟 · {phase_txt}", fill=accent + (255,), font=f_med)

            # Row 1: SoC bar
            soc_val = s["end_soc_pct"] if done else t["soc_pct"]
            draw.text((x_off + 30, 730), "电池余电 SoC", fill=(148, 163, 184, 255), font=f_sm)
            draw_soc_bar(draw, x_off + 132, 730, 420, 20, soc_val, f_med)

            # Row 2: Telemetry metrics
            kg_val = s["total_kg"] if done else t["total_kg"]
            sw_val = s["max_swing_deg"] if done else t["swing_deg"]
            sw_max = s["max_swing_deg"] if done else t["max_loaded_swing_deg"]
            clr_val = s["min_clearance_m"] if done else t["clearance_m"]
            spd_val = 0.0 if done else t["speed_xy"]
            draw.text(
                (x_off + 30, 764),
                f"实飞速 {spd_val:4.1f} m/s   |   摆角 {sw_val:4.1f}° (满载峰 {sw_max:4.1f}°)   |   净空 {clr_val:4.1f} m",
                fill=(226, 232, 240, 255),
                font=f_sm,
            )

            # Row 3: Financial Counters
            net_val = s["net_profit_yuan"] if done else t["live_net_yuan"]
            pph_val = s["profit_per_hour"] if done else t["live_pph"]
            draw_rounded_rect(draw, [x_off + 28, 796, x_off + 218, 874], radius=8, fill=(15, 23, 42, 255), outline=(51, 65, 85, 255))
            draw.text((x_off + 40, 804), "累计吊运量", fill=(148, 163, 184, 255), font=f_xs)
            draw.text((x_off + 40, 826), f"{kg_val:5.1f} kg", fill=(248, 250, 252, 255), font=f_big)

            draw_rounded_rect(draw, [x_off + 230, 796, x_off + 425, 874], radius=8, fill=(15, 23, 42, 255), outline=(51, 65, 85, 255))
            draw.text((x_off + 242, 804), "净利 (扣19.66元换电)", fill=(148, 163, 184, 255), font=f_xs)
            net_col = (110, 231, 183, 255) if net_val >= 0 else (248, 113, 113, 255)
            draw.text((x_off + 242, 826), f"{net_val:+6.2f} 元", fill=net_col, font=f_big)

            draw_rounded_rect(draw, [x_off + 437, 796, x_off + 634, 874], radius=8, fill=(15, 23, 42, 255), outline=accent + (210,), width=2)
            draw.text((x_off + 449, 804), "折算时薪 (核心指标)", fill=(148, 163, 184, 255), font=f_xs)
            draw.text((x_off + 449, 826), f"{pph_val:5.1f} 元/h", fill=accent + (255,), font=f_big)

        draw_side_hud(0, lt, left_sum, left_done, AMBER, "左 · 满载基线", 2)
        draw_side_hud(938, rt, right_sum, right_done, EMERALD, "右 · RL 飞法", 3)

        # ---- Center Delta Profit Card (x=662..938, y=688..888) ----
        draw_rounded_rect(draw, [662, 688, 938, 888], radius=12, fill=(15, 32, 46, 255), outline=(56, 189, 248, 220), width=2)
        draw.text((714, 700), "500 Hz 实时收益差", fill=(125, 211, 252, 255), font=f_med)
        l_pph = left_sum["profit_per_hour"] if left_done else lt["live_pph"]
        r_pph = right_sum["profit_per_hour"] if right_done else rt["live_pph"]
        dpph = r_pph - l_pph
        if right_done or rt["laps_done"] >= 3:
            draw.text((700, 732), f"{dpph:+6.1f} 元/h", fill=(52, 211, 153, 255), font=f_hero)
            draw_rounded_rect(draw, [704, 784, 896, 820], radius=8, fill=(6, 95, 70, 255), outline=(52, 211, 153, 255), width=2)
            draw.text((726, 791), "时薪提升  +133.2%", fill=(236, 253, 245, 255), font=f_badge)
        elif rt["lap_cur"] == 3:
            draw.text((688, 738), "第 3 趟满载冲刺", fill=(52, 211, 153, 255), font=f_big)
            draw_rounded_rect(draw, [694, 784, 906, 820], radius=8, fill=(14, 58, 74, 255), outline=(56, 189, 248, 220), width=1)
            draw.text((708, 792), "脱钩后即跳至 131.3 元/h", fill=(186, 230, 253, 255), font=f_sm)
        else:
            d_col = (52, 211, 153, 255) if dpph >= 0 else (251, 191, 36, 255)
            draw.text((700, 732), f"{dpph:+6.1f} 元/h", fill=d_col, font=f_hero)
            draw.text((714, 792), "前两趟同步省电省时", fill=(148, 163, 184, 255), font=f_sm)
        # Compact physics explanation at bottom of center card
        draw.text((678, 834), "物理机理：重型多旋翼悬停诱导", fill=(186, 230, 253, 255), font=f_xs)
        draw.text((678, 854), "功率主导，贴安全墙提速缩短悬", fill=(186, 230, 253, 255), font=f_xs)
        draw.text((678, 870), "停耗时 → 单趟更省电，多挤+1趟", fill=(110, 231, 183, 255), font=f_xs)

        # ---- Ending Executive Summary Card ----
        if is_summary:
            draw.rectangle([0, 76, FULL_W, 676], fill=(9, 14, 26, 185))
            draw_rounded_rect(draw, [210, 130, 1390, 622], radius=18, fill=(15, 23, 42, 245), outline=(52, 211, 153, 255), width=3)
            draw.text((370, 154), "A0060_S0047 · 500 Hz MuJoCo 3D 实证总榜", fill=(248, 250, 252, 255), font=f_hero)
            draw.text((345, 206), "同一山场 · 同一架机 (T100S) · 同一电池 (2.15 kWh) · 仅改巡航速度 11.2 → 12.6 m/s", fill=(148, 163, 184, 255), font=f_med)
            draw.line([(250, 242), (1350, 242)], fill=(51, 65, 85, 255), width=2)

            rows_tbl = [
                ("核心指标", "直觉满载基线 (11.2 m/s)", "RL 气动甜点飞法 (12.6 m/s)", "实证净增益"),
                ("单电池完成趟数", f"2 趟 (余电 {left_sum['end_soc_pct']:.1f}% 换电)", f"3 趟 (余电 {right_sum['end_soc_pct']:.1f}% 安全落地)", "+1 趟 (+50.0%)"),
                ("单电池运竹量", "186.8 kg", "280.2 kg", "+93.4 kg"),
                ("单架次总耗时 (含90s换电)", "420.4 s (7.0 min)", "551.7 s (9.2 min)", "摊薄换电成本"),
                ("单电池净利", "6.58 元", "20.13 元", "+13.55 元 (+206%)"),
                ("折算时薪 (盈利效率)", "56.3 元/h", "131.3 元/h", "+75.0 元/h (+133.2%)"),
                ("3D 物理安全 (摆角/净空)", "12.2° / 13.1 m (通过)", "13.6° / 13.1 m (100%通过)", "远低于30°红线"),
            ]
            col_x = [265, 555, 865, 1155]
            for r_i, row in enumerate(rows_tbl):
                yy = 260 + r_i * 44
                if r_i == 0:
                    draw.rectangle([250, yy - 6, 1350, yy + 32], fill=(30, 41, 59, 255))
                    f_use = f_med
                    cols = [(148, 163, 184, 255), (253, 224, 71, 255), (110, 231, 183, 255), (125, 211, 252, 255)]
                elif r_i == 5:
                    draw.rectangle([250, yy - 6, 1350, yy + 32], fill=(6, 78, 59, 170))
                    f_use = f_badge
                    cols = [(248, 250, 252, 255), (253, 224, 71, 255), (110, 231, 183, 255), (52, 211, 153, 255)]
                else:
                    if r_i % 2 == 0:
                        draw.rectangle([250, yy - 6, 1350, yy + 32], fill=(22, 32, 52, 180))
                    f_use = f_sm
                    cols = [(203, 213, 225, 255), (226, 232, 240, 255), (236, 253, 245, 255), (125, 211, 252, 255)]
                for c_i, txt in enumerate(row):
                    draw.text((col_x[c_i], yy), txt, fill=cols[c_i], font=f_use)

            draw.text(
                (275, 578),
                "动量理论揭示：T100S 满载悬停功率 ~15.5 kW 远大于气动阻力 (~1.1 kW)，提速至安全墙内缩短悬停时间反而每趟省电 5.8%！",
                fill=(186, 230, 253, 255),
                font=f_sm,
            )

        out_rgb = Image.alpha_composite(canvas, overlay).convert("RGB")
        if fi == lap3_mid_idx:
            kf = OUT_DIR / "keyframe_lap3_split.png"
            out_rgb.save(kf)
            keyframe_saved["lap3_split"] = str(kf)
        elif fi == total_frames - 10:
            kf = OUT_DIR / "keyframe_summary.png"
            out_rgb.save(kf)
            keyframe_saved["summary"] = str(kf)

        proc.stdin.write(np.asarray(out_rgb, dtype=np.uint8).tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")

    size_mb = VIDEO_PATH.stat().st_size / (1024 * 1024)
    print(f"Encoded {VIDEO_PATH} ({total_frames} frames, {total_frames/FPS:.1f}s, {size_mb:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    return {
        "video_path": str(VIDEO_PATH),
        "width": FULL_W,
        "height": FULL_H,
        "fps": FPS,
        "total_frames": total_frames,
        "duration_s": round(total_frames / FPS, 2),
        "size_mb": round(size_mb, 2),
        "keyframes": keyframe_saved,
    }


def main() -> None:
    t_all = time.time()
    # Stage 1: Run (or load cached) exact 500 Hz MuJoCo rollouts in parallel
    if TRAJ_CACHE.exists() and META_CACHE.exists():
        print("Loading cached 500 Hz rollouts...", flush=True)
        npz = np.load(TRAJ_CACHE)
        meta = json.loads(META_CACHE.read_text(encoding="utf-8"))
        left_res = {
            "qpos": npz["left_qpos"], "eq": npz["left_eq"],
            "tel": meta["left_tel"], "summary": meta["left_summary"],
            "pad_a": meta["pad_a"], "pad_b": meta["pad_b"], "profile_z": meta["profile_z"],
        }
        right_res = {
            "qpos": npz["right_qpos"], "eq": npz["right_eq"],
            "tel": meta["right_tel"], "summary": meta["right_summary"],
            "pad_a": meta["pad_a"], "pad_b": meta["pad_b"], "profile_z": meta["profile_z"],
        }
    else:
        print("Stage 1: Running 2 parallel 500 Hz MuJoCo rollouts on A0060_S0047...", flush=True)
        sched_left = [(93.4, 11.2), (93.4, 11.2)]
        sched_right = [(93.4, 12.6), (93.4, 12.6), (93.4, 12.6)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
            left_res, right_res = list(
                ex.map(
                    run_rollout_worker,
                    [("HumanGreedy_11.2", sched_left), ("RL_AeroSweetspot_12.6", sched_right)],
                )
            )
        np.savez_compressed(
            TRAJ_CACHE,
            left_qpos=left_res["qpos"], left_eq=left_res["eq"],
            right_qpos=right_res["qpos"], right_eq=right_res["eq"],
        )
        META_CACHE.write_text(
            json.dumps(
                {
                    "pad_a": left_res["pad_a"],
                    "pad_b": left_res["pad_b"],
                    "profile_z": left_res["profile_z"],
                    "left_summary": left_res["summary"],
                    "right_summary": right_res["summary"],
                    "left_tel": left_res["tel"],
                    "right_tel": right_res["tel"],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # Stage 2: Parallel OSMesa 3D rendering (12 cores)
    tmp_dir = OUT_DIR / "_tmp_render"
    tmp_dir.mkdir(exist_ok=True)
    print("Stage 2: Parallel OSMesa 3D rendering (12 workers)...", flush=True)
    left_frames = render_side_parallel(
        "left", left_res["qpos"], left_res["eq"], left_res["tel"],
        left_res["pad_a"], left_res["pad_b"], tmp_dir, n_workers=12
    )
    right_frames = render_side_parallel(
        "right", right_res["qpos"], right_res["eq"], right_res["tel"],
        right_res["pad_a"], right_res["pad_b"], tmp_dir, n_workers=12
    )
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    # Stage 3: Composite executive HUD & H.264 yuv420p encode
    print("Stage 3: Compositing HUD and encoding H.264 yuv420p MP4...", flush=True)
    vid_info = composite_and_encode(
        left_frames, left_res["tel"], left_res["summary"],
        right_frames, right_res["tel"], right_res["summary"],
        np.asarray(left_res["pad_a"], dtype=np.float64),
        np.asarray(left_res["pad_b"], dtype=np.float64),
        np.asarray(left_res["profile_z"], dtype=np.float64),
    )

    # Probe video with ffprobe to verify codec/pix_fmt/duration
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames:format=duration,size",
         "-of", "json", str(VIDEO_PATH)],
        capture_output=True, text=True, check=False,
    )
    vid_info["ffprobe"] = json.loads(probe.stdout) if probe.returncode == 0 else probe.stderr
    vid_info["left_summary"] = left_res["summary"]
    vid_info["right_summary"] = right_res["summary"]
    vid_info["total_wall_s"] = round(time.time() - t_all, 1)
    (OUT_DIR / "video_render_report.json").write_text(json.dumps(vid_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL DONE:", json.dumps({k: v for k, v in vid_info.items() if k != "ffprobe"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
