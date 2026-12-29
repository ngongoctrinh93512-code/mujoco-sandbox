#!/usr/bin/env python3
"""Zero-external-dependency Python SDK & CLI for the Zhushan Blender Render API.

Usage in student / RL / OpenWAM code:
    from zhushan_render_client import RenderClient

    client = RenderClient("http://127.0.0.1:18290", api_key=os.environ.get("RENDER_API_KEY"))
    res = client.render_rollout(
        waypoints=[
            {"t_s": 0.0, "x": 120.0, "y": -4.0, "z": 142.0, "load_kg": 85.0},
            {"t_s": 2.0, "x": 165.0, "y":  2.0, "z": 146.5, "load_kg": 85.0},
            {"t_s": 4.0, "x": 210.0, "y":  0.0, "z": 141.0, "load_kg": 85.0},
        ],
        out_dir="./rollout_demo",
        camera={"width": 960, "height": 540, "fps": 4.0},
    )
    print(res.mp4_path, res.npz_path)
    c2w_cv = res.load_c2w(view="forward", convention="opencv")  # requires numpy only if called

Strictly uses Python standard library only (urllib, json, pathlib, argparse).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union


class RenderAPIError(RuntimeError):
    """Raised when the Render API returns an HTTP error or a job fails."""

    def __init__(self, message: str, status_code: Optional[int] = None, detail: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


@dataclass
class RenderResult:
    """Convenient handle to a completed render job and its locally downloaded artifacts."""

    job_id: str
    summary: Dict[str, Any]
    out_dir: Optional[Path] = None
    downloaded: Dict[str, Path] = field(default_factory=dict)

    @property
    def mp4_path(self) -> Optional[Path]:
        return self.downloaded.get("forward.mp4") or next(
            (p for name, p in self.downloaded.items() if name.endswith(".mp4")), None
        )

    @property
    def npz_path(self) -> Optional[Path]:
        return next((p for name, p in self.downloaded.items() if name.endswith(".npz")), None)

    @property
    def parquet_path(self) -> Optional[Path]:
        return next((p for name, p in self.downloaded.items() if name.endswith(".parquet")), None)

    @property
    def manifest_path(self) -> Optional[Path]:
        return self.downloaded.get("manifest.json")

    @property
    def raw_npy_paths(self) -> Dict[str, Path]:
        return {name: p for name, p in self.downloaded.items() if name.endswith("_rgb.npy")}

    @property
    def anomaly_summary(self) -> Dict[str, Any]:
        return dict(self.summary.get("anomaly_summary") or {})

    @property
    def intrinsics(self) -> Dict[str, Any]:
        return dict(self.summary.get("intrinsics") or {})

    def load_npz(self) -> Dict[str, Any]:
        """Load downloaded frames_*.npz into a dict of NumPy arrays (imports numpy lazily)."""
        if self.npz_path is None or not self.npz_path.is_file():
            raise FileNotFoundError("No downloaded .npz artifact available; ensure 'frames_npz' is in outputs and out_dir is set.")
        import numpy as np  # lazy import so SDK stays zero-dep when not loading arrays

        with np.load(self.npz_path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def load_c2w(self, view: str = "forward", convention: str = "opencv"):
        """Return (N, 4, 4) camera-to-world array in 'opencv' or 'blender' convention."""
        if convention not in ("opencv", "blender"):
            raise ValueError("convention must be 'opencv' or 'blender'")
        data = self.load_npz()
        key = f"c2w_{view}_{convention}"
        if key not in data:
            raise KeyError(f"Key {key!r} not in NPZ; available keys: {sorted(data.keys())}")
        return data[key]

    def load_K(self, view: str = "forward"):
        """Return (3, 3) camera intrinsics matrix K for the requested view."""
        data = self.load_npz()
        key = f"K_{view}"
        if key not in data:
            raise KeyError(f"Key {key!r} not in NPZ")
        return data[key]


class RenderClient:
    """Zero-dependency HTTP client for the Zhushan reusable Blender Render API."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: float = 180.0,
    ) -> None:
        raw_url = base_url or os.environ.get("ZHUSHAN_RENDER_API_URL", "http://127.0.0.1:18290")
        self.base_url = raw_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("RENDER_API_KEY", "")
        self.timeout_s = float(timeout_s)

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {"Accept": "application/json", "User-Agent": "zhushan-render-client/1.0"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            h.update(extra)
        return h

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout_s: Optional[float] = None,
    ) -> Any:
        url = f"{self.base_url}{path}" if path.startswith("/") else f"{self.base_url}/{path}"
        data = None
        headers = self._headers()
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
                detail = parsed.get("detail", parsed)
            except Exception:
                detail = body
            raise RenderAPIError(f"HTTP {e.code} {method} {path}: {detail}", status_code=e.code, detail=detail) from e
        except urllib.error.URLError as e:
            raise RenderAPIError(f"Connection error for {url}: {e.reason}") from e

    def health(self) -> Dict[str, Any]:
        return self._request_json("GET", "/v1/health")

    def schema(self) -> Dict[str, Any]:
        return self._request_json("GET", "/v1/schema")

    def scenes(self) -> List[Dict[str, Any]]:
        return self._request_json("GET", "/v1/scenes")

    def scene(self, scene_id: str) -> Dict[str, Any]:
        return self._request_json("GET", f"/v1/scenes/{urllib.parse.quote(scene_id)}")

    def keepalive(self) -> Dict[str, Any]:
        return self._request_json("POST", "/v1/keepalive")

    def submit_render(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request_json("POST", "/v1/render", payload=payload)

    def render_sync(self, payload: Dict[str, Any], timeout_s: Optional[float] = None) -> Dict[str, Any]:
        return self._request_json("POST", "/v1/render/sync", payload=payload, timeout_s=timeout_s or max(self.timeout_s, 300.0))

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self._request_json("GET", f"/v1/jobs/{urllib.parse.quote(job_id)}")

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self._request_json("GET", f"/v1/jobs?limit={int(limit)}")

    def delete_job(self, job_id: str, keep_record: bool = False) -> Dict[str, Any]:
        q = "?keep_record=true" if keep_record else ""
        return self._request_json("DELETE", f"/v1/jobs/{urllib.parse.quote(job_id)}{q}")

    def wait_job(
        self,
        job_id: str,
        poll_interval_s: float = 0.5,
        timeout_s: float = 3600.0,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            info = self.get_job(job_id)
            if on_progress is not None:
                on_progress(info)
            st = info.get("status")
            if st == "completed":
                return info
            if st in ("failed", "cancelled"):
                raise RenderAPIError(f"Job {job_id} ended with status={st}: {info.get('error')}", detail=info)
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for job {job_id} (last status={st})")
            time.sleep(poll_interval_s)

    def download_file(self, job_id: str, filename: str, dest_path: Union[str, Path]) -> Path:
        dst = Path(dest_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        safe_parts = "/".join(urllib.parse.quote(p) for p in filename.split("/"))
        url = f"{self.base_url}/v1/jobs/{urllib.parse.quote(job_id)}/download/{safe_parts}"
        req = urllib.request.Request(url, headers=self._headers({"Accept": "*/*"}), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp, dst.open("wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        except urllib.error.HTTPError as e:
            raise RenderAPIError(f"Download failed HTTP {e.code} for {url}", status_code=e.code) from e
        return dst

    def download_all(
        self,
        job_summary_or_id: Union[str, Dict[str, Any]],
        out_dir: Union[str, Path],
        only_kinds: Optional[Iterable[str]] = None,
    ) -> Dict[str, Path]:
        summary = self.get_job(job_summary_or_id) if isinstance(job_summary_or_id, str) else job_summary_or_id
        job_id = str(summary["job_id"])
        kind_filter = set(only_kinds) if only_kinds is not None else None
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        out: Dict[str, Path] = {}
        for art in summary.get("artifacts", []):
            if kind_filter is not None and art.get("kind") not in kind_filter:
                continue
            fname = str(art["filename"])
            out[fname] = self.download_file(job_id, fname, root / fname)
        return out

    @staticmethod
    def _coerce_points(
        points: Sequence[Any],
        default_fps: float = 10.0,
    ) -> List[Dict[str, Any]]:
        """Accept list[dict] OR array-like rows [t_s, x, y, z, (load_kg)] / [x, y, z]."""
        out: List[Dict[str, Any]] = []
        for idx, pt in enumerate(points):
            if isinstance(pt, dict):
                out.append(dict(pt))
            else:
                vals = list(pt)
                if len(vals) == 3:
                    out.append({"t_s": round(idx / default_fps, 4), "x": float(vals[0]), "y": float(vals[1]), "z": float(vals[2])})
                elif len(vals) == 4:
                    out.append({"t_s": float(vals[0]), "x": float(vals[1]), "y": float(vals[2]), "z": float(vals[3])})
                elif len(vals) >= 5:
                    out.append({
                        "t_s": float(vals[0]),
                        "x": float(vals[1]),
                        "y": float(vals[2]),
                        "z": float(vals[3]),
                        "load_kg": float(vals[4]),
                    })
                else:
                    raise ValueError(f"Unsupported trajectory row length {len(vals)} at index {idx}")
        return out

    def render_rollout(
        self,
        waypoints: Optional[Sequence[Any]] = None,
        frames: Optional[Sequence[Any]] = None,
        source_file: Optional[Union[str, Dict[str, Any]]] = None,
        out_dir: Optional[Union[str, Path]] = None,
        scene_id: str = "A0048_S0035",
        coord_type: str = "local_enu",
        wgs84_z_mode: str = "msl_m",
        camera: Optional[Dict[str, Any]] = None,
        environment: Optional[Dict[str, Any]] = None,
        safety: Optional[Dict[str, Any]] = None,
        render: Optional[Dict[str, Any]] = None,
        trajectory_extra: Optional[Dict[str, Any]] = None,
        sync: Optional[bool] = None,
        poll_interval_s: float = 0.4,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        cleanup_remote: bool = False,
    ) -> RenderResult:
        """One-line helper for RL / OpenWAM trajectory rollouts -> mp4 + frames_10hz.npz + c2w."""
        cam_cfg = dict(camera or {})
        fps = float(cam_cfg.get("fps", 10.0))
        traj: Dict[str, Any] = {"coord_type": coord_type, "wgs84_z_mode": wgs84_z_mode}
        if trajectory_extra:
            traj.update(trajectory_extra)

        est_frames = 0
        if waypoints is not None:
            pts = self._coerce_points(waypoints, default_fps=fps)
            traj["waypoints"] = pts
            if len(pts) >= 2:
                est_frames = int(round((float(pts[-1]["t_s"]) - float(pts[0]["t_s"])) * fps)) + 1
        elif frames is not None:
            pts = self._coerce_points(frames, default_fps=fps)
            traj["frames"] = pts
            est_frames = len(pts)
        elif source_file is not None:
            traj["source_file"] = source_file
            est_frames = 999  # unknown upfront -> default async unless sync=True
        else:
            raise ValueError("Provide one of waypoints=, frames=, or source_file=")

        payload: Dict[str, Any] = {
            "scene_id": scene_id,
            "trajectory": traj,
            "camera": cam_cfg,
            "environment": dict(environment or {}),
            "safety": dict(safety or {}),
            "render": dict(render or {}),
        }

        use_sync = (est_frames <= 120) if sync is None else bool(sync)
        if use_sync:
            summary = self.render_sync(payload)
        else:
            sub = self.submit_render(payload)
            summary = self.wait_job(sub["job_id"], poll_interval_s=poll_interval_s, on_progress=on_progress)

        job_id = str(summary["job_id"])
        downloaded: Dict[str, Path] = {}
        out_path = Path(out_dir) if out_dir is not None else None
        if out_path is not None:
            downloaded = self.download_all(summary, out_path)
        if cleanup_remote:
            try:
                self.delete_job(job_id)
            except Exception:
                pass
        return RenderResult(job_id=job_id, summary=summary, out_dir=out_path, downloaded=downloaded)


def _cli() -> int:
    ap = argparse.ArgumentParser(description="Zhushan Blender Render API CLI (zero external dependencies).")
    ap.add_argument("--url", default=os.environ.get("ZHUSHAN_RENDER_API_URL", "http://127.0.0.1:18290"))
    ap.add_argument("--api-key", default=os.environ.get("RENDER_API_KEY", ""))
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health", help="Show server health, GPU, worker, and idle status")
    sub.add_parser("scenes", help="List registered scenes")
    sub.add_parser("schema", help="Print schema version & example payload names")

    p_r = sub.add_parser("render", help="Submit a JSON render payload file")
    p_r.add_argument("--payload", required=True, help="Path to JSON request payload")
    p_r.add_argument("--sync", action="store_true", help="Use POST /v1/render/sync (<=120 frames)")
    p_r.add_argument("--wait", action="store_true", help="Wait for async job to finish")
    p_r.add_argument("--out-dir", default="", help="Download all artifacts into this directory")

    p_s = sub.add_parser("status", help="Inspect a job status")
    p_s.add_argument("job_id")

    p_d = sub.add_parser("download", help="Download all artifacts for a job")
    p_d.add_argument("job_id")
    p_d.add_argument("--out-dir", required=True)

    p_x = sub.add_parser("delete", help="Cancel/delete a job")
    p_x.add_argument("job_id")

    args = ap.parse_args()
    cli = RenderClient(base_url=args.url, api_key=args.api_key)

    if args.cmd == "health":
        print(json.dumps(cli.health(), indent=2, ensure_ascii=False))
    elif args.cmd == "scenes":
        print(json.dumps(cli.scenes(), indent=2, ensure_ascii=False))
    elif args.cmd == "schema":
        sc = cli.schema()
        print(json.dumps({"schema_version": sc["schema_version"], "examples": list(sc["examples"].keys())}, indent=2, ensure_ascii=False))
    elif args.cmd == "render":
        payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
        if args.sync:
            res = cli.render_sync(payload)
        else:
            res = cli.submit_render(payload)
            if args.wait or args.out_dir:
                res = cli.wait_job(res["job_id"])
        if args.out_dir and res.get("status") == "completed":
            dl = cli.download_all(res, args.out_dir)
            res["downloaded_local"] = {k: str(v) for k, v in dl.items()}
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "status":
        print(json.dumps(cli.get_job(args.job_id), indent=2, ensure_ascii=False))
    elif args.cmd == "download":
        dl = cli.download_all(args.job_id, args.out_dir)
        print(json.dumps({k: str(v) for k, v in dl.items()}, indent=2, ensure_ascii=False))
    elif args.cmd == "delete":
        print(json.dumps(cli.delete_job(args.job_id), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
