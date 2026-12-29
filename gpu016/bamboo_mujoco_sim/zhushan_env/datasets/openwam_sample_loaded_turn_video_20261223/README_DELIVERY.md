# OpenWAM 重载转弯交付样例（纯视频版）— A0048_S0035 / R5384117865 (lap_01 / seg_01)

- 机型与日期：`T100S`，RTK Fix `99.8%`，原始 10 Hz 零丢帧，地形中心走廊（距四边 >190 m，无云底图，雷达零回退）。
- 原生画幅：`1920 × 1080` (16:9)，无 HUD/字幕/水印；双路独立导出（前视 + 机腹下视）。
- **纯视频交付**（不含散装 1,404 张 PNG，另附 2 张 `frame_0160` 无损参考 PNG 供像素核对）：
  - `master_10hz/` (10 Hz, 501 帧): `*_ffv1.mkv`（真无损）、`*_crf14_10hz.mp4`（视觉无损 H.264）、`*_preview_10hz.mp4`（高画质 H.264 CRF 18）。
  - `train_4hz/` (4 Hz, 201 帧): `*_ffv1.mkv`（真无损）、`*_preview_4hz.mp4`（H.264 CRF 18）；其中 101 帧与母版完全重合（SHA256 逐字节一致），100 个中间时刻（.25/.75 s）**按插值状态在 Blender 中真实渲染**，绝无邻帧复制。
- 逐帧数据与清单：`frame_data_10hz.npz`、`frame_data_4hz.npz`、`frame_map_10hz.csv`、`frame_map_4hz.csv`、`segment_manifest.json`、`dataset_manifest.json`。
- 全量视频编码体积实测：见 `_benchmarks/video_codec_benchmark.json`。
