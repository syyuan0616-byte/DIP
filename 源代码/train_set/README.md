# 通用场景实验结果与行车调参资料

本目录保存红杯子和人物的实验结果，以及选车规则调试和深度测距校准使用的输入、阶段结果与验收记录。实验使用预训练模型，调整了检测阈值、前车筛选规则和距离换算参数，没有重新训练网络权重。运行网页无需加载本目录。

## 通用场景实验结果

[红杯子](results/red_cup/) 和 [人物](results/person/) 目录各包含输入图、检测框、实例分割、深度图、距离标注、中间处理图及 `metrics.json`。两个场景的 [汇总指标](results/summary.json) 可直接查看。

从源代码目录运行 `python generate_results.py` 可重新生成 `train_set/results/` 下的默认结果。若要保留原结果，请使用新标签，例如 `python generate_results.py --tag check`。

## 快速核对

- [报告第 4.3 节的第 735 帧原图](02_detection/dino_tuned20/frames/frame_000735.jpg) · [该帧选车结果](02_detection/dino_tuned20/boxed/frame_000735.jpg)。在行车模式上传原图，设车速为 72 km/h，选择 Grounding DINO、SAM2 和 ZoeDepth。报告中的模型距离为 45.24 m，TTC 为 2.26 s。这张图来自选车实验，不属于下列 37 帧。
- [37 帧与雷达配对索引](03_depth/frame_index.tsv) 列出图片路径、帧号、用途、时间差和参考距离。原图按用途分为 [16 帧校准](03_depth/calibration/) 和 [21 帧留出验收](03_depth/validation/)。三种模型使用同一划分，均来自同一视频片段。
- [三模型分段误差对照](03_depth/zoedepth_recalibrated/model_comparison.tsv) 汇总近、中、远距离和总体结果。TSV 可用表格软件按制表符分列打开，相对误差 0.05 表示 5%。

## 01_source · 原始输入

来源为 comma.ai 的 comma2k19 数据集，Example_1 中 2018-08-02--08-34-47 行程第 40 段。保留原有数据文件的相对层级和仓库许可文件。

| 文件 | 用途 |
| --- | --- |
| `video.hevc`、`preview.png` | 原始视频码流和预览图。共 1,200 帧，帧号从 0 开始。播放器需支持 HEVC |
| `global_pose/frame_times` | 对应每帧的设备时间戳，单位为秒。索引另列相对首帧时间 |
| `processed_log/CAN/radar/t`、`value` | 雷达时间戳和观测值。按从 0 起算的列号，0、1、5 分别用于前向距离、横向位置、轨迹编号 |
| `processed_log/CAN/speed/t`、`value` | 同段车速记录，网页演示车速由用户手动输入 |
| `camera_intrinsics.txt` | 数据集相机内参，原始焦距为 910 像素 |

无扩展名的数组可用 NumPy 的 `np.load` 读取。37 帧实验从时间差不超过 55 ms、横向位置绝对值不超过 1.45 m、前向距离为正的观测中筛选候选，再结合轨迹编号、画面与前车中心复核。雷达记录来自数据集，具体车辆对应关系为暂定配对，未经独立真值验证。

## 02_detection · 选车实验

各轮的 `frames/` 保存输入图片，`boxed/` 保存画框结果。不同轮次可能复用同一帧，不能把各轮数量直接相加作为独立样本量。

| 目录 | 内容 |
| --- | --- |
| `round1/`、`round20/` | 早期 11 帧、20 帧的图片、雷达配对文本与测距误差工作簿 |
| `candidates20/` | 多车候选框与复核表 |
| `tuned20/`、`new_selection20/` | YOLO-World 与 Grounded-SAM 同帧调参对比、新抽 20 帧选车复核 |
| `dino_baseline20/`、`dino_tuned20/` | Grounding DINO 与 SAM2 的基线和调参后另一组 20 帧，详见各自的 selection_review.tsv |

## 03_depth · 测距校准

`depth_anything_v2_eval/` 保存早期测距评估。三个以 `_recalibrated` 结尾的目录分别保存 Depth Anything V2、Metric3D、ZoeDepth 的校准参数（calibration_parameters.txt）、逐帧结果（frame_results.tsv）和分段验收表（acceptance_summary.tsv）。

校准集用于拟合参数。留出验收集含近距 6 帧、中距 10 帧、远距 5 帧。近距要求每帧绝对误差不超过 1 m 且平均绝对相对误差不超过 5%，中距分别为 2 m 和 8%，超过 60 m 时要求每帧绝对相对误差不超过 10%。校准结果用于离线分析，网页仍显示当前模型输出。

## 04_intermediate · 中间记录

- `recal_frames/` 和 `recal_radar.json` 保存初筛的 60 帧和雷达候选。初筛与最终的 37 帧用途不同。
- `recal_selected*.jpg`、`recal_points.json` 保存最终抽帧的局部拼图和人工核对的前车中心。
- `depth_recal_raw.json`、`depth_recal_manual.json`、`metric3d_records.json` 和 `zoedepth_records.json` 保存拟合前的观测与模型输出。
- 其余 JSON、拼图及复核草表用于追溯早期实验。正式统计以各轮复核表和分段验收表为准。


## 05_scripts · 行车实验复算脚本

[05_scripts/](05_scripts/) 包含视频抽帧、雷达配对、选车复核及三种深度模型的标定和误差汇总脚本。从仓库的 `源代码/` 目录运行。

| 命令 | 用途 | 输出位置 |
| --- | --- | --- |
| `python train_set/05_scripts/run_all.py` | 重新抽取 37 帧、核对雷达配对，并用归档的模型观测值复算，无需安装模型权重 | `train_set/rerun/` |
| `python train_set/05_scripts/run_all.py --reinfer` | 重新运行模型并复算，需先补齐模型文件与依赖 | `train_set/rerun_models/` |

命令所需依赖、输出表和单帧测试方法见[实验脚本说明](05_scripts/README.md)。
