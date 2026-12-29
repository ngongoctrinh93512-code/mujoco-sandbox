#!/usr/bin/env python3
"""Reusable SegFormer-B1 ridge/road inference module matching jl1_nanping_jiangxi_spreading_z18_20261022."""
from pathlib import Path
import hashlib
import re
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

ORIGIN = 20037508.342789244
Z18_PIXEL = 2 * ORIGIN / (2**18 * 256)
CORE_TILES = 6
CORE_PIXELS = CORE_TILES * 256  # 1536
HALO_PIXELS = 192
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_MODEL_PATH = Path("/data/fp_bunds_imagery_20261209/inference/models/mix_pseudo_step1500.pt")
DEFAULT_CONFIG_DIR = Path("/data/fp_bunds_imagery_20261209/inference/models/segformer_config")
EXPECTED_SHA256 = "46aabf9c089952a9bb7c966eb2b305fd15387e2e6cf8d36e589cf845a38eb8e7"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def starts(length: int):
    return [0] if length <= 512 else sorted(set([*range(0, length - 511, 384), length - 512]))


def _remap_legacy_segformer_key(k: str) -> str:
    k = re.sub(r"^segformer\.encoder\.patch_embeddings\.(\d+)\.", r"segformer.stages.\1.patch_embeddings.", k)
    k = re.sub(r"^segformer\.encoder\.layer_norm\.(\d+)\.", r"segformer.stages.\1.layer_norm.", k)
    k = re.sub(r"^segformer\.encoder\.block\.(\d+)\.(\d+)\.", r"segformer.stages.\1.blocks.\2.", k)
    k = k.replace(".layer_norm_1.", ".layernorm_before.")
    k = k.replace(".layer_norm_2.", ".layernorm_after.")
    k = k.replace(".attention.self.query.", ".attention.q_proj.")
    k = k.replace(".attention.self.key.", ".attention.k_proj.")
    k = k.replace(".attention.self.value.", ".attention.v_proj.")
    k = k.replace(".attention.output.dense.", ".attention.o_proj.")
    k = k.replace(".attention.self.sr.", ".attention.sequence_reduction.sequence_reduction.")
    k = k.replace(".attention.self.layer_norm.", ".attention.sequence_reduction.layer_norm.")
    k = k.replace(".mlp.dense1.", ".mlp.fc1.")
    k = k.replace(".mlp.dense2.", ".mlp.fc2.")
    k = re.sub(r"^decode_head\.linear_c\.(\d+)\.", r"decode_head.linear_projections.\1.", k)
    return k


def load_ridge_new_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    device: str = "cuda",
    verify_sha: bool = True,
):
    if verify_sha:
        actual = sha256_file(model_path)
        assert actual == EXPECTED_SHA256, f"Model SHA mismatch: {actual} != {EXPECTED_SHA256}"
    config = SegformerConfig.from_pretrained(str(config_dir))
    config.num_labels = 3
    config.id2label = {0: "background", 1: "ridge", 2: "road"}
    config.label2id = {"background": 0, "ridge": 1, "road": 2}
    model = SegformerForSemanticSegmentation(config)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    expected_keys = set(model.state_dict().keys())
    if set(sd.keys()) != expected_keys:
        sd = {_remap_legacy_segformer_key(k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def infer_ridge_probabilities(rgb: np.ndarray, model, device: str = "cuda", batch: int = 8) -> np.ndarray:
    """Run bicubic x2, 512/384 sliding window, mean logits -> softmax -> bilinear resize back to native.
    Returns float32 array of shape (2, H, W): channel 0 = ridge prob, channel 1 = road prob.
    """
    size = (rgb.shape[1], rgb.shape[0])  # (W, H)
    scale = 2
    a = np.asarray(
        Image.fromarray(rgb).resize((size[0] * scale, size[1] * scale), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    h, w = a.shape[:2]
    coords = [(y, x) for y in starts(h) for x in starts(w)]
    sums = np.zeros((3, h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.uint16)

    with torch.inference_mode():
        for start in range(0, len(coords), batch):
            items = coords[start : start + batch]
            a_batch = np.stack([((a[y : y + 512, x : x + 512] - MEAN) / STD).transpose(2, 0, 1) for y, x in items])
            tensor = torch.from_numpy(a_batch).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(pixel_values=tensor).logits
            values = F.interpolate(logits.float(), size=(512, 512), mode="bilinear", align_corners=False).cpu().numpy()
            for (y, x), z in zip(items, values):
                sums[:, y : y + 512, x : x + 512] += z
            for y, x in items:
                count[y : y + 512, x : x + 512] += 1

    assert count.min() > 0
    z = sums / count
    z -= z.max(axis=0, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=0, keepdims=True)
    out = np.stack([np.asarray(Image.fromarray(v).resize(size, Image.Resampling.BILINEAR)) for v in p[1:]])
    assert np.isfinite(out).all()
    return out


def probs_to_labels(prob_2hw: np.ndarray, valid: np.ndarray, ridge_thr: float = 0.4, road_thr: float = 0.5) -> np.ndarray:
    """Convert (2, H, W) [ridge, road] probabilities + bool valid mask to uint8 labels {0, 1, 2, 255}."""
    res = (prob_2hw[0] >= ridge_thr).astype(np.uint8)
    res[prob_2hw[1] >= road_thr] = 2
    res[~valid] = 255
    return res
