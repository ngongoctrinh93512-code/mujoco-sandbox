# DJI Agras/T100S 实拍遥控器参考视频集 (`real_rc_reference_videos/`)

- **来源**：`/Users/hangyu/Desktop/顺遂2026/大疆汇报_20260813/视频`（7 个 MP4，共 27.41 MB）
- **TOS 备份**：`tos://truckops-backup/tmp_transfer/real_rc_videos_20261222/raw/`
- **关键帧索引**：见 `catalog.json` 与 `reference_keyframes/`（每视频 3 张）

## ⚠️ 重要使用边界（为何不直接喂给世界模型训练）
这 7 段视频是**手机翻拍 DJI RC Plus 遥控器屏幕**或**地面外部仰拍**素材，存在反光、手指遮挡、屏幕透视畸变、写死 HUD 图标，且**缺乏帧级同步的 10 Hz 飞行遥测 / 动作 / 相机内外参**。

因此它们在 `zhushan_env` v2.3 中的定位是**视觉与 UI 1:1 标定参考**：
1. 标定 `world_model_renderer.py` 的双机位焦段、机臂边角、毛竹/道路/货车/扎束竹捆材质与四川雾气层次；
2. 像素级 1:1 复刻 `compose_dji_rc_hud.py` 的 DJI RC Plus 界面（绿条状态栏、右上 `货物距离`/`摆动角度`、`弃绳/消摆/添加`、三枚航点跳转白卡、下视 AR 同心圆、左下副摄+实时紫线轨迹卫星小地图、360° 避障雷达与 2×3 遥测栏）；
3. 真正的**干净无 HUD 世界模型训练视频**由 `world_model_renderer.py`（Blender CPU Cycles）结合 `real_10hz_to_world_model.py`（真实 10 Hz 飞手轨迹对齐）或 `AeroLift_v2.2_Final` 闭环仿真产出，存放于 `../datasets/world_model_v23_starter/` 与 `../datasets/showcase_v23_hd/`。
