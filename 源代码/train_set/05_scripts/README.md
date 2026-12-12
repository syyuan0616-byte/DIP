# 复核行车实验

以下命令从含有 `server.py` 的源代码目录运行。使用已安装基础依赖的 Python 环境，建议先执行 `conda activate dip`。所有输出均保存在 `train_set/` 下，重复执行会更新相应复算目录。原始视频、标注、历史结果和模型权重不会被覆盖。

红杯子和人物的结果见 [通用场景结果](../results/)。如需重新生成，请从源代码目录运行 `python generate_results.py`，下方行车实验脚本不会改写这些结果。

## 快速复算

```bat
python train_set/05_scripts/run_all.py
```

脚本从原视频重新抽取 37 帧并检查雷达配对，再使用保存的候选框、掩膜深度和人工中心观测量复算。需要 NumPy 和支持 HEVC 的 OpenCV，无需启动网站或加载深度模型。查看 `rerun/model_comparison.tsv`。最后一步将 6 种方案各 4 行统计与归档对照，若不一致会报错。

| 脚本 | 输入与输出 |
| --- | --- |
| `extract_frames.py` | 按 frame_index.tsv 从第 0 帧顺序解码，输出 frames/calibration 和 frames/validation，检查时间戳与归档 JPEG |
| `radar_matching.py` | 读取原始 CAN 数组，按时间差、横向位置和前向距离筛选，导出 radar_candidates.json、radar_pairs.tsv |
| `compare_yolo.py` | 同一批 20 帧调整前后的选车、配对和误差对比，见 detection/yolo_comparison.tsv |
| `detection_evaluation.py` | 从历史候选与人工中心重算三轮选车结果，并在 DINO 基线候选上比较五种车道宽度，见 detection/lane_sweep.tsv |
| `depth_anything_calibration.py` | 拟合逆深度和车框宽度融合方案，保留原校准作为对照 |
| `metric3d_calibration.py` | 使用焦距修正后的中心距离拟合比例和线性参数 |
| `zoedepth_calibration.py` | 拟合比例、线性和掩膜偏移校正方案 |
| `compare_models.py` | 在三种校准程序完成后合并分段验收结果 |
| `infer_depth.py` | 重新获取模型观测值，由下述完整流程调用 |
| `common.py` | 项目相对路径、帧划分检查和表格读写 |

各模型的 `*_recalibrated/` 输出目录包含拟合参数、逐帧结果和验收统计。帧号和雷达轨迹编号仅适用于本片段。配对采用人工复核过的候选轨迹，不能视为经过独立确认的车辆真值。

## 使用本地权重重新推理

先按[模型说明](../../models/README.md)安装 Grounding DINO、SAM2、Depth Anything V2、Metric3D 和 ZoeDepth 所需依赖。CPU 上整轮推理耗时较长。

```bat
python train_set/05_scripts/run_all.py --reinfer
```

结果单独写入 `rerun_models/`。程序在重新抽取的图片上调用网站处理函数，先用 Grounding DINO、SAM2 和 Depth Anything V2 生成观测，再复用本轮检测框，分别运行 SAM2 与两种米制模型。人工前车中心、轨迹选择和样本划分沿用原实验。若验收帧不足 21 张，程序停止并提示，避免以更少的样本进行比较。新推理受版本与硬件影响，数值可能与归档略有区别。

如只想测试当前网页的选车模型，可分别执行以下命令。第二条还需 YOLO-World 与 CLIP。去掉 `--limit 1` 可处理相应组的 20 帧。输出位于 `rerun/live/`。

```bat
python train_set/05_scripts/detection_evaluation.py --live dino_tuned20 --limit 1
python train_set/05_scripts/detection_evaluation.py --live new_selection20 --limit 1
```

## 如何理解样本数

- 16 帧用于拟合，21 帧独立留出用于验收。两组来自同一片段，无法据此推断其他路况的精度。
- 原实验中第 166、174、182、190 帧的最终框未覆盖人工中心。中心拟合保留这些人工观测，车框宽度融合仅用其余 12 个有效校准框。ZoeDepth 对这些缺失的自动观测使用人工中心值加校准集估计的掩膜偏移。
- 选车复核以人工中心同时落入检测框和最终框为命中。模糊或遮挡帧单列。宽度搜索只比较原候选框的重新排序，不能还原被检测阈值过滤的候选，也不替代重新分割。
