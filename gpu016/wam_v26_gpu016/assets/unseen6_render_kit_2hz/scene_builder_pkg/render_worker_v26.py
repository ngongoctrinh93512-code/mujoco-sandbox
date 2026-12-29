#!/usr/bin/env python3
"""
Persistent Multi-GPU Cloud Render Worker for A0048_S0035 v2.6 Full-Flight 1080p@10Hz Production.

Runs inside a single Blender process pinned to ONE physical GPU via `hide_gpu.so`:
  ALLOW_GPU_IDX=<k> CUDA_VISIBLE_DEVICES=<k> LD_PRELOAD=/workspace/hide_gpu.so \
    blender -b /workspace/assets/A0048_S0035_v26_Forward.blend -P render_worker_v26.py -- ...

Features:
  - Loads `.blend` ONCE per GPU, then loops over the shared queue until empty.
  - Atomic `fcntl.flock` queue claiming across N GPU workers + skips any flight already marked done
    locally OR on TOS (100% restart/resume & Spot-safe!).
  - Strict `ffprobe` frame-count & resolution validation before uploading.
  - Uploads `forward_10hz.mp4`, `frames_10hz.parquet`, `frames_10hz.npz`, `flight_manifest.json`,
    and `done.json` directly to Volcengine TOS (`tosutil cp`), retries up to 3x on transient errors,
    then IMMEDIATELY deletes local `forward_10hz.mp4` so 100 GiB free system disk never fills up!
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from render_trajectory_v26 import TrajectoryRendererV26


def _tos_cp(local_path: Path, tos_url: str, tosutil_bin: str = "tosutil", retries: int = 3):
    last_err = None
    for attempt in range(1, retries + 1):
        p = subprocess.run([tosutil_bin, "cp", str(local_path), tos_url], capture_output=True, text=True)
        if p.returncode == 0:
            return
        last_err = f"rc={p.returncode} stderr={p.stderr[-300:]}"
        time.sleep(2.0 * attempt)
    raise RuntimeError(f"tosutil cp failed for {local_path} -> {tos_url}: {last_err}")


def _tos_exists(tos_url: str, tosutil_bin: str = "tosutil") -> bool:
    p = subprocess.run([tosutil_bin, "stat", tos_url], capture_output=True, text=True)
    return p.returncode == 0


def _claim_next_rid(queue_file: Path, state_dir: Path, worker_id: str) -> str | None:
    lock_path = state_dir / "queue.lock"
    claimed_dir = state_dir / "claimed"
    done_dir = state_dir / "done"
    claimed_dir.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)

    rids = [ln.strip() for ln in queue_file.read_text().splitlines() if ln.strip()]
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            for rid in rids:
                if (done_dir / f"{rid}.json").exists():
                    continue
                cpath = claimed_dir / f"{rid}.lock"
                if cpath.exists():
                    continue
                cpath.write_text(json.dumps({"worker": worker_id, "pid": os.getpid(), "ts": time.time()}))
                return rid
            return None
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--queue-file", required=True)
    ap.add_argument("--prep-flights-dir", required=True)
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--work-tmp-dir", required=True)
    ap.add_argument("--tos-prefix", required=True, help="e.g. tos://truckops-backup/openwam_A0048_v26_1080p10hz_20261227")
    ap.add_argument("--tosutil-bin", default="/usr/local/bin/tosutil")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--weather", default="sichuan_clear")
    ap.add_argument("--codec", default="h264_nvenc")
    ap.add_argument("--crf", type=int, default=21)
    ap.add_argument("--pipe-mode", default="anim_nvenc")
    ap.add_argument("--check-tos-skip", action="store_true", help="Skip if done.json already exists in TOS")
    ap.add_argument("--gpu-name", default="")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    queue_file = Path(args.queue_file)
    prep_dir = Path(args.prep_flights_dir)
    state_dir = Path(args.state_dir)
    work_tmp = Path(args.work_tmp_dir) / args.worker_id
    work_tmp.mkdir(parents=True, exist_ok=True)
    tos_base = args.tos_prefix.rstrip("/")

    gpu_label = args.gpu_name
    if not gpu_label:
        try:
            idx = os.environ.get("ALLOW_GPU_IDX", "0")
            env_clean = os.environ.copy()
            env_clean.pop("LD_PRELOAD", None)
            env_clean.pop("ALLOW_GPU_IDX", None)
            gpu_label = subprocess.check_output(
                ["nvidia-smi", "-i", idx, "--query-gpu=name", "--format=csv,noheader"], text=True, env=env_clean
            ).strip()
        except Exception:
            gpu_label = f"gpu_{os.environ.get('ALLOW_GPU_IDX', '0')}"

    print(f"[{args.worker_id}] Initializing persistent TrajectoryRendererV26 on {gpu_label}...", flush=True)
    renderer = TrajectoryRendererV26(
        blend_path=None,  # .blend already loaded via `blender -b <blend>`
        engine="EEVEE", device="GPU", samples=args.samples,
        threads=args.threads, weather=args.weather,
    )
    print(f"[{args.worker_id}] Ready (load={renderer.load_wall_s}s, nvenc={renderer.nvenc_ok}, engine={renderer.engine_actual})", flush=True)

    done_count = 0
    while True:
        rid = _claim_next_rid(queue_file, state_dir, args.worker_id)
        if rid is None:
            print(f"[{args.worker_id}] Queue empty. Rendered {done_count} flights. Exiting cleanly.", flush=True)
            break

        t_flight0 = time.time()
        fdir = prep_dir / rid
        tos_flight = f"{tos_base}/flights/{rid}"
        done_marker_local = state_dir / "done" / f"{rid}.json"
        claim_path = state_dir / "claimed" / f"{rid}.lock"

        try:
            if args.check_tos_skip and _tos_exists(f"{tos_flight}/done.json", args.tosutil_bin):
                done_marker_local.write_text(json.dumps({"rid": rid, "skipped_existing_tos": True, "ts": time.time()}))
                print(f"[{args.worker_id}] SKIP {rid} (already on TOS)", flush=True)
                continue

            npz_path = fdir / "frames_10hz.npz"
            pq_path = fdir / "frames_10hz.parquet"
            man_path = fdir / "flight_manifest.json"
            out_mp4 = work_tmp / f"{rid}_forward_10hz.mp4"

            print(f"[{args.worker_id}] START {rid} ...", flush=True)
            rep = renderer.render_trajectory(
                out_mp4=out_mp4,
                traj_npz=npz_path,
                width=args.width, height=args.height, fps=args.fps,
                weather=args.weather, samples=args.samples,
                codec=args.codec, crf=args.crf, pipe_mode=args.pipe_mode,
                heading_mode="explicit_c2w",
                visual_clamp=True,
            )

            # Update flight_manifest.json with exact render & video verification metadata
            manifest = json.loads(man_path.read_text())
            manifest["render_info"] = {
                "worker_id": args.worker_id,
                "host": socket.gethostname(),
                "gpu": gpu_label,
                "engine": rep["engine"],
                "samples": args.samples,
                "weather": rep["weather"],
                "pipe_mode": rep["pipe_mode"],
                "codec": rep["codec"],
                "crf": rep["crf"],
                "width": rep["width"],
                "height": rep["height"],
                "fps": rep["fps_video"],
                "n_frames_verified": rep["ffprobe"]["nb_read_frames_int"],
                "file_bytes": rep["file_bytes"],
                "file_mb": rep["file_mb"],
                "sha256_mp4": rep["sha256"],
                "render_wall_s": rep["render_wall_s"],
                "render_fps": rep["render_fps"],
                "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            man_out = work_tmp / f"{rid}_flight_manifest.json"
            man_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

            # Upload all 4 deliverables + done.json (done.json ALWAYS LAST so sync sees complete set!)
            t_up0 = time.time()
            _tos_cp(out_mp4, f"{tos_flight}/forward_10hz.mp4", args.tosutil_bin)
            _tos_cp(pq_path, f"{tos_flight}/frames_10hz.parquet", args.tosutil_bin)
            _tos_cp(npz_path, f"{tos_flight}/frames_10hz.npz", args.tosutil_bin)
            _tos_cp(man_out, f"{tos_flight}/flight_manifest.json", args.tosutil_bin)
            up_wall_s = round(time.time() - t_up0, 2)

            done_doc = {
                "ok": True,
                "rid": rid,
                "n_frames": rep["n_frames"],
                "file_mb": rep["file_mb"],
                "sha256_mp4": rep["sha256"],
                "render_fps": rep["render_fps"],
                "render_wall_s": rep["render_wall_s"],
                "upload_wall_s": up_wall_s,
                "total_flight_s": round(time.time() - t_flight0, 2),
                "worker_id": args.worker_id,
                "gpu": gpu_label,
                "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            done_tmp = work_tmp / f"{rid}_done.json"
            done_tmp.write_text(json.dumps(done_doc, indent=2, ensure_ascii=False))
            _tos_cp(done_tmp, f"{tos_flight}/done.json", args.tosutil_bin)

            # Immediately remove local MP4 to keep 100 GiB free system disk clean!
            out_mp4.unlink(missing_ok=True)
            man_out.unlink(missing_ok=True)
            done_tmp.unlink(missing_ok=True)
            done_marker_local.write_text(json.dumps(done_doc))
            done_count += 1
            print(
                f"[{args.worker_id}] DONE {rid}: {rep['n_frames']}f, {rep['file_mb']}MB, "
                f"{rep['render_fps']:.2f} fps (ren={rep['render_wall_s']}s, up={up_wall_s}s)",
                flush=True,
            )
        except Exception as exc:
            err_dir = state_dir / "errors"
            err_dir.mkdir(parents=True, exist_ok=True)
            (err_dir / f"{rid}.err").write_text(f"{time.strftime('%FT%TZ', time.gmtime())} {args.worker_id}: {exc}\n")
            claim_path.unlink(missing_ok=True)  # release claim so another attempt can retry
            print(f"[{args.worker_id}] ERROR on {rid}: {exc}", flush=True)
            time.sleep(2.0)


if __name__ == "__main__":
    main()
