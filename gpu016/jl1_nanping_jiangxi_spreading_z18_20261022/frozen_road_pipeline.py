#!/usr/bin/env python3
"""Build Nanping z16 mosaics and stream the pinned dual-head model over them."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import sys
import time

ORIGIN = 20037508.342789244
TILE_SIZE = 256


def log(*parts):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *parts, flush=True)


def mosaic_geometry(plan):
    x0, y0, x1, y1 = plan["bounds_xyz"]
    tile_extent = 2 * ORIGIN / (1 << plan["zoom"])
    return {
        "width": (x1 - x0 + 1) * TILE_SIZE,
        "height": (y1 - y0 + 1) * TILE_SIZE,
        "pixel_size": tile_extent / TILE_SIZE,
        "left": -ORIGIN + x0 * tile_extent,
        "top": ORIGIN - y0 * tile_extent,
    }


def core_blocks(width, height, core_size):
    return [
        (x, y, min(core_size, width - x), min(core_size, height - y))
        for y in range(0, height, core_size)
        for x in range(0, width, core_size)
    ]


def halo_window(core, width, height, halo, factor):
    x, y, core_width, core_height = core
    read_x = max(0, x - halo)
    read_y = max(0, y - halo)
    read_right = min(width, x + core_width + halo)
    read_bottom = min(height, y + core_height + halo)
    window = (read_x, read_y, read_right - read_x, read_bottom - read_y)
    crop = (
        (x - read_x) * factor,
        (y - read_y) * factor,
        core_width * factor,
        core_height * factor,
    )
    return window, crop


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def build_mosaic(root, layer, plan_path, output):
    import numpy as np
    from PIL import Image
    import rasterio
    from rasterio.transform import Affine
    from rasterio.windows import Window

    plan = json.loads(plan_path.read_text())
    geometry = mosaic_geometry(plan)
    if output.exists():
        with rasterio.open(output) as source:
            expected = (geometry["width"], geometry["height"])
            if (source.width, source.height) != expected or source.count != 3:
                raise ValueError(f"Existing mosaic has unexpected shape: {output}")
        log("MOSAIC EXISTS", output)
        return
    tile_root = root / layer / "tiles"
    missing = [
        (x, y) for x, y in plan["coords"]
        if not (tile_root / str(x) / f"{y}.tile").is_file()
    ]
    if missing:
        raise RuntimeError(f"Cannot mosaic: {len(missing)} tiles are missing")

    x0, y0, _, _ = plan["bounds_xyz"]
    pixel = geometry["pixel_size"]
    transform = Affine(pixel, 0, geometry["left"], 0, -pixel, geometry["top"])
    temporary = output.with_suffix(".part.tif")
    profile = {
        "driver": "GTiff", "count": 3, "dtype": "uint8",
        "width": geometry["width"], "height": geometry["height"],
        "crs": "EPSG:3857", "transform": transform,
        "tiled": True, "blockxsize": 256, "blockysize": 256,
        "compress": "deflate", "predictor": 2, "BIGTIFF": "YES",
        "SPARSE_OK": "TRUE", "nodata": 0,
    }
    start = time.monotonic()
    with rasterio.open(temporary, "w", **profile) as destination:
        destination.update_tags(
            region=plan["region"], layer=layer, zoom=plan["zoom"],
            source="api.jl1mall.com/getTile", tile_count=len(plan["coords"]),
            boundary_rule="all_touched administrative tile mask",
        )
        for index, (x, y) in enumerate(plan["coords"], 1):
            path = tile_root / str(x) / f"{y}.tile"
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            destination.write(
                np.moveaxis(rgb, 2, 0),
                window=Window((x - x0) * 256, (y - y0) * 256, 256, 256),
            )
            if index % 1000 == 0 or index == len(plan["coords"]):
                log("MOSAIC", layer, f"{index}/{len(plan['coords'])}",
                    f"{index / len(plan['coords']):.1%}")
    temporary.replace(output)
    log("MOSAIC COMPLETE", output, output.stat().st_size,
        "seconds", round(time.monotonic() - start, 1))


def starts(length):
    return [0] if length <= 512 else sorted(set([
        *range(0, length - 511, 384), length - 512
    ]))


def load_models(release, runtime_scripts, backbone_path, device):
    import torch

    manifest = json.loads((release / "model.json").read_text())
    for relative, expected in manifest["files"].items():
        path = release / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Pinned release SHA256 mismatch: {path}")

    runtime_bundle = runtime_scripts.parent
    sys.path[:0] = [
        str(runtime_bundle / "runtime/timm_121"),
        str(runtime_bundle / "runtime"),
        str(runtime_scripts),
        str(release / "code"),
    ]
    import dinov3_linear as dino
    from candidates import CandidateHead
    from inference_runtime import load_backbone, autocast

    dino.CKPT = str(backbone_path)
    precision = "bf16" if device == "cuda" else "fp32"
    torch.set_num_threads(int(os.environ.get("N_WORKERS", "10")))
    backbone = load_backbone(device, "torch", precision).eval()
    heads = {}
    metadata = {}
    for task, key in (("landcover", "landcover"), ("roads", "roads")):
        path = release / manifest["heads"][key]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        classes = len(checkpoint["class_names"])
        kind = checkpoint["kind"]
        if kind.endswith("_ext"):
            kind = kind.replace("8_ext", "").replace("3_ext", "")
        model = CandidateHead(kind, num_classes=classes)
        model.load_state_dict(checkpoint["model"], strict=True)
        heads[task] = model.to(device).eval()
        metadata[task] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "kind": checkpoint["kind"],
            "class_names": checkpoint["class_names"],
        }
    from cloud_head import CloudHead
    ck = torch.load(release / manifest['heads']['cloud'], map_location='cpu', weights_only=True)
    cloud = CloudHead()
    cloud.load_state_dict(ck['model'], strict=True)
    heads['cloud'] = cloud.to(device).eval()
    metadata['cloud'] = {'sha256': manifest['files'][manifest['heads']['cloud']], 'threshold': 0.5}
    mean = torch.tensor(dino.MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(dino.STD, device=device).view(1, 3, 1, 1)
    return torch, backbone, heads, mean, std, autocast, precision, metadata, manifest


def infer_chunk(rgb, batch, model_parts):
    import numpy as np

    torch, backbone, heads, mean, std, autocast, precision, _metadata, _manifest = model_parts
    device = mean.device.type
    height, width = rgb.shape[:2]
    coordinates = [(y, x) for y in starts(height) for x in starts(width)]
    sums = {
        "landcover": np.zeros((8, height, width), np.float32),
        "roads": np.zeros((3, height, width), np.float32),
        "cloud": np.zeros((1, height, width), np.float32),
    }
    coverage = np.zeros((height, width), np.uint16)
    for left in range(0, len(coordinates), batch):
        chunk = coordinates[left:left + batch]
        tiles = np.zeros((len(chunk), 512, 512, 3), np.float32)
        for index, (y, x) in enumerate(chunk):
            patch_height = min(512, height - y)
            patch_width = min(512, width - x)
            tiles[index, :patch_height, :patch_width] = (
                rgb[y:y + patch_height, x:x + patch_width] / 255
            )
        pixels = torch.from_numpy(tiles.transpose(0, 3, 1, 2)).to(device)
        with torch.inference_mode(), autocast(device, precision):
            features = torch.cat(backbone.get_intermediate_layers(
                (pixels - mean) / std, n=(5, 11, 17, 23),
                reshape=True, norm=True,
            ), 1).float()
            logits = {
                key: (torch.sigmoid(head(features, pixels).float()) if key == "cloud" else head(features, pixels).float()).cpu().numpy()
                for key, head in heads.items()
            }
        for index, (y, x) in enumerate(chunk):
            patch_height = min(512, height - y)
            patch_width = min(512, width - x)
            coverage[y:y + patch_height, x:x + patch_width] += 1
            for key, values in logits.items():
                sums[key][:, y:y + patch_height, x:x + patch_width] += (
                    values[index, :, :patch_height, :patch_width]
                )
    if coverage.min() == 0:
        raise RuntimeError("Inference chunk has uncovered pixels")
    result = {key: values.argmax(0).astype(np.uint8) for key, values in sums.items() if key != 'cloud'}
    result['cloud_probability'] = (sums['cloud'][0] / coverage * 255).clip(0, 255).astype(np.uint8)
    result['cloud_mask'] = (sums['cloud'][0] / coverage >= 0.5).astype(np.uint8)
    return result


def create_label_dataset(path, source, factor, nodata):
    import rasterio
    from rasterio.transform import Affine

    profile = source.profile.copy()
    profile.update(
        driver="GTiff", count=1, dtype="uint8",
        width=source.width * factor, height=source.height * factor,
        transform=source.transform * Affine.scale(1 / factor),
        tiled=True, blockxsize=512, blockysize=512, compress="deflate",
        BIGTIFF="YES", SPARSE_OK="TRUE", nodata=nodata,
    )
    return rasterio.open(path, "w", **profile)


def run_inference(image, output, release, runtime_scripts, backbone_path,
                  device, batch, core_size, halo, factor=2, input_zoom=17):
    import numpy as np
    from PIL import Image
    import rasterio
    from rasterio.windows import Window

    factor = int(factor)
    output.mkdir(parents=True, exist_ok=True)
    land_part = output / "landcover_labels.part.tif"
    roads_part = output / "roads_labels.part.tif"
    progress_path = output / "completed_blocks.jsonl"
    report_path = output / "progress.json"

    if (output / 'report.json').exists():
        log('ALREADY COMPLETE', output)
        return
    model_parts = load_models(release, runtime_scripts, backbone_path, device)
    metadata, manifest = model_parts[-2], model_parts[-1]
    with rasterio.open(image) as source:
        blocks = core_blocks(source.width, source.height, core_size)
        completed = set()
        if progress_path.exists():
            completed = {
                int(line) for line in progress_path.read_text().splitlines() if line.strip()
            }
        if bool(land_part.exists()) != bool(roads_part.exists()):
            raise RuntimeError("Partial outputs are inconsistent; inspect before resuming")
        if land_part.exists():
            landcover = rasterio.open(land_part, "r+")
            roads = rasterio.open(roads_part, "r+")
        else:
            if completed:
                raise RuntimeError("Progress exists without partial outputs")
            landcover = create_label_dataset(land_part, source, factor, 0)
            roads = create_label_dataset(roads_part, source, factor, 255)
        cloud_paths = {k: output / (k + '.part.tif') for k in ('cloud_probability', 'cloud_mask')}
        cloud_ds = {k: rasterio.open(p, 'r+') if p.exists() else create_label_dataset(p, source, factor, None if k == 'cloud_probability' else 255) for k,p in cloud_paths.items()}
        start = time.monotonic()
        try:
            for block_index, core in enumerate(blocks):
                if block_index in completed:
                    continue
                read, crop = halo_window(
                    core, source.width, source.height, halo, factor
                )
                read_x, read_y, read_width, read_height = read
                rgb = np.moveaxis(source.read(
                    [1, 2, 3], window=Window(*read)
                ), 0, 2)
                valid = (source.dataset_mask(window=Window(*read)) > 0) & np.any(rgb > 0, axis=2)
                output_size = (read_width * factor, read_height * factor)
                valid_up = np.asarray(Image.fromarray(valid).resize(
                    output_size, Image.Resampling.NEAREST
                ))
                crop_x, crop_y, crop_width, crop_height = crop
                valid_core = valid_up[
                    crop_y:crop_y + crop_height, crop_x:crop_x + crop_width
                ]
                if valid.any():
                    rgb_up = np.asarray(Image.fromarray(rgb).resize(
                        output_size, Image.Resampling.BICUBIC
                    ))
                    predicted = infer_chunk(rgb_up, batch, model_parts)
                    land_data = predicted["landcover"][
                        crop_y:crop_y + crop_height,
                        crop_x:crop_x + crop_width,
                    ] + 1
                    road_data = predicted["roads"][
                        crop_y:crop_y + crop_height,
                        crop_x:crop_x + crop_width,
                    ]
                    land_data[~valid_core] = 0
                    road_data[~valid_core] = 255
                else:
                    land_data = np.zeros((crop_height, crop_width), np.uint8)
                    road_data = np.full((crop_height, crop_width), 255, np.uint8)
                x, y, core_width, core_height = core
                destination_window = Window(
                    x * factor, y * factor,
                    core_width * factor, core_height * factor,
                )
                for key, ds in cloud_ds.items():
                    data = predicted[key][crop_y:crop_y+crop_height, crop_x:crop_x+crop_width].copy() if valid.any() else np.full((crop_height,crop_width),255,np.uint8)
                    data[~valid_core] = 0 if key == 'cloud_probability' else 255
                    ds.write(data, 1, window=destination_window)
                landcover.write(land_data, 1, window=destination_window)
                roads.write(road_data, 1, window=destination_window)
                # Commit GDAL writes before checkpointing a block, so resume cannot skip unwritten pixels.
                landcover.close(); roads.close()
                for ds in cloud_ds.values(): ds.close()
                landcover = rasterio.open(land_part, 'r+'); roads = rasterio.open(roads_part, 'r+')
                cloud_ds = {k: rasterio.open(p, 'r+') for k,p in cloud_paths.items()}
                with progress_path.open("a") as stream:
                    stream.write(f"{block_index}\n")
                completed.add(block_index)
                if True:
                    elapsed = time.monotonic() - start
                    state = {
                        "stage": "inference",
                        "image": str(image),
                        "model_id": manifest["model_id"],
                        "blocks_total": len(blocks),
                        "blocks_completed": len(completed),
                        "core_size_source_pixels": core_size,
                        "halo_source_pixels": halo,
                        "input_grid_zoom": input_zoom,
                        "output_grid_zoom": input_zoom + int(math.log2(factor)),
                        "batch": batch,
                        "device": device,
                        "elapsed_seconds_this_run": round(elapsed, 1),
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    atomic_json(report_path, state)
                    log("INFERENCE", f"{len(completed)}/{len(blocks)}",
                        f"{len(completed) / len(blocks):.1%}",
                        "seconds", round(elapsed, 1))
        finally:
            landcover.close()
            roads.close()
            for ds in cloud_ds.values(): ds.close()

    if len(completed) != len(blocks):
        raise RuntimeError("Inference stopped before all blocks completed")
    land_final = output / "landcover_labels.tif"
    roads_final = output / "roads_labels.tif"
    for key,p in cloud_paths.items(): p.replace(output / (key + '.tif'))
    land_part.replace(land_final)
    roads_part.replace(roads_final)
    report = json.loads(report_path.read_text())
    report.update(
        stage="complete", heads=metadata,
        landcover_ids="1 forest, 2 shrub-grass, 3 crop, 4 bare, 5 unpaved, 6 hard road, 7 built, 8 water; 0 nodata",
        road_ids="0 non-road, 1 unpaved, 2 hard road; 255 nodata",
        validation_boundary="model predictions; not independently verified ground truth",
        landcover_output=str(land_final), roads_output=str(roads_final),
    )
    atomic_json(output / "report.json", report)
    log("INFERENCE COMPLETE", output)


def make_previews(image, output, max_side=1800):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import rasterio
    from rasterio.enums import Resampling

    with rasterio.open(image) as source:
        scale = min(1.0, max_side / max(source.width, source.height))
        width = max(1, round(source.width * scale))
        height = max(1, round(source.height * scale))
        rgb = np.moveaxis(source.read(
            [1, 2, 3], out_shape=(3, height, width),
            resampling=Resampling.bilinear,
        ), 0, 2)
    palettes = {
        "landcover": (
            np.array([[18,150,56],[142,194,94],[220,110,172],[255,214,35],
                      [252,126,15],[237,45,51],[132,132,132],[35,125,219]], np.uint8),
            ["forest","shrub-grass","crop","bare","unpaved","hard road","built","water"],
            1, 0,
        ),
        "cloud": (
            np.array([[255,0,255]], np.uint8),
            ["cloud p>=0.5"], 1, 255,
        ),
        "roads": (
            np.array([[252,126,15],[237,45,51]], np.uint8),
            ["unpaved","hard road"], 1, 255,
        ),
    }
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 20) if Path(font_path).exists() else ImageFont.load_default()
    for task, (colors, names, first_id, nodata) in palettes.items():
        with rasterio.open(output / ("cloud_mask.tif" if task == "cloud" else f"{task}_labels.tif")) as labels_source:
            labels = labels_source.read(
                1, out_shape=(height, width), resampling=Resampling.nearest
            )
        overlay = rgb.copy()
        for offset, color in enumerate(colors):
            mask = labels == first_id + offset
            overlay[mask] = (0.55 * rgb[mask] + 0.45 * color).astype(np.uint8)
        canvas = Image.new("RGB", (max(width, 720), height + 115), "white")
        canvas.paste(Image.fromarray(overlay), ((canvas.width - width) // 2, 0))
        draw = ImageDraw.Draw(canvas)
        for index, (name, color) in enumerate(zip(names, colors)):
            x = 15 + (index % 4) * (canvas.width // 4)
            y = height + 12 + (index // 4) * 40
            draw.rectangle((x, y, x + 22, y + 22), fill=tuple(color))
            draw.text((x + 30, y), name, font=font, fill="black")
        canvas.save(output / f"{task}_overlay_legend.jpg", quality=92)
        log("PREVIEW", output / f"{task}_overlay_legend.jpg")


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    mosaic = subparsers.add_parser("mosaic")
    mosaic.add_argument("--root", type=Path, required=True)
    mosaic.add_argument("--layer", required=True)
    mosaic.add_argument("--plan", type=Path, required=True)
    mosaic.add_argument("--output", type=Path, required=True)
    inference = subparsers.add_parser("infer")
    inference.add_argument("--image", type=Path, required=True)
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--release", type=Path, default=Path("/data/satellite_default_20260927"))
    inference.add_argument("--runtime-scripts", type=Path, default=Path("/data/forest_benchmark_20260924/scripts"))
    inference.add_argument("--backbone", type=Path, default=Path("/data/sam3_lora/dinov3/model.safetensors"))
    inference.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    inference.add_argument("--batch", type=int, default=4)
    inference.add_argument("--core-size", type=int, default=768)
    inference.add_argument("--halo", type=int, default=192)
    inference.add_argument("--factor", type=int, default=2)
    inference.add_argument("--input-zoom", type=int, default=17)
    preview = subparsers.add_parser("preview")
    preview.add_argument("--image", type=Path, required=True)
    preview.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "mosaic":
        build_mosaic(args.root, args.layer, args.plan, args.output)
    elif args.command == "infer":
        run_inference(
            args.image, args.output, args.release, args.runtime_scripts,
            args.backbone, args.device, args.batch, args.core_size, args.halo,
            args.factor, args.input_zoom,
        )
    else:
        make_previews(args.image, args.output)


if __name__ == "__main__":
    main()
