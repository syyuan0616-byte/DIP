# 图像中的目标检测与距离感知

数字图像处理课程大作业 · 选题二

网页接收一张图片和目标描述，输出目标类别、置信度、检测框、实例掩膜、深度图和距离估计。通用模式提供红杯子和人物样例，行车模式支持前车检测和碰撞时间（TTC）预警。

**首次运行建议先试红杯子。** 传统流程只需基础环境。要体验行车模型测距和预警，请继续完成第 3 节的安装步骤。

## 1. 安装与启动

解压从 GitHub 下载的 ZIP 文件或克隆仓库后，双击源代码目录中唯一的 **`run_demo.bat`**。启动器会优先查找 `dip`，然后尝试项目的 `.venv`、已激活的环境、其他已登记的 Conda 环境和系统 Python。找到能导入网站后端的解释器后，会打印路径并启动网页。

**自动查找失败时**，在启动窗口输入已登记的 Conda 环境名（例如 `dip`）、环境文件夹路径或 `python.exe` 完整路径。路径可以带引号。输入不正确时可以重试，直接回车退出。若自动选中的环境缺少所需模型依赖，可在源代码目录的命令提示符中运行 `run_demo.bat --select` 重新指定。

如果电脑上尚未安装项目依赖，打开 Anaconda Prompt，按以下步骤安装。请将第一行路径换成实际解压位置。如果已有 `dip` 环境，跳过创建命令。

```bat
cd /d "D:\解压位置\源代码"
conda create -n dip python=3.10 -y
conda activate dip
python -m pip install -r requirements.txt
run_demo.bat --check
run_demo.bat
```

- `run_demo.bat --check` 只检查网站后端和网页入口，不加载模型，不打开浏览器。自动检查失败时返回错误码，使用 `run_demo.bat --select --check` 可交互式检查指定环境。
- 可直接运行 `run_demo.bat dip` 或 `run_demo.bat "C:\实际路径\python.exe"`。也可用 `set "DIP_PYTHON=C:\实际路径\python.exe"` 为当前命令窗口指定环境。命令行指定优先，执行 `set "DIP_PYTHON="` 可清除该变量。
- 启动器在服务就绪后打开浏览器，默认网址为 <http://127.0.0.1:8000/>。若端口已占用，自动改用空闲端口，以终端打印的地址为准。使用 `run_demo.bat --no-browser` 可关闭自动打开网页的功能。关闭服务请按 `Ctrl+C`。
- 已激活 Python 环境时，也可以执行 `python launch_local.py`。若没有 Conda，可在源代码目录执行以下命令创建项目环境。

```bat
py -3.10 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python launch_local.py
```

## 2. 使用三个内置样例

选择场景和样例后，确认左侧预览图、目标描述及模型选项，点击“开始处理”。右侧上方显示数值，下方可查看各阶段图像。

| 模式与样例 | 输入文件 | 提示词 | 操作与核对方法 |
| --- | --- | --- | --- |
| 通用 · 红杯子 | `samples/red_cup.jpg` | `red cup` | 三项均选传统方法。查看杯身和杯柄的分割效果，几何距离约 0.24 m。 |
| 通用 · 人物 | `samples/person.jpg` | `the person` | 三项均选传统方法。查看头部和上身的掩膜，几何距离约 0.92 m。 |
| 行车 · 前车 | `samples/driving.jpg` | `car` | 填写正数车速，例如 72 km/h。按第 3 节选择模型，查看候选车辆、选中的前车、模型距离和 TTC。 |

以上通用样例的参考值来自本机默认参数（垂直视场角 50°，目标高度自动估计）。更改视场角或目标高度会改变几何测距结果。也可以点击“上传本地图片”，或点击“摄像头抓拍”并授权，再按预览底部的圆形快门固定当前帧。

## 3. 启用行车模型测距

请先按[根目录说明](../README.md)下载 Grounding DINO、SAM2 和 ZoeDepth 的四个权重文件。`requirements.txt` 会安装 OpenCV、NumPy、Pillow 和 ONNX Runtime，其他模型依赖在该文件中以注释列出。使用第 1 节的 Python 3.10 环境时，可在关闭服务后执行以下 CPU 版安装命令：

```bat
conda activate dip
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.45.2 timm
run_demo.bat
```

切换到“行车”后，页面可能自动选中 YOLO-World。要使用第 735 帧实验的模型组合，请手动确认 **目标检测选 Grounding DINO、实例分割选 SAM2、深度估计选 ZoeDepth**。首次加载模型时请等待处理完成。

### 行车结果对照

| 来源 | 车速 | ZoeDepth 模型距离 | TTC | 页面提示 |
| --- | ---: | ---: | ---: | --- |
| 提交的 `demo视频.mp4`（约第 59 秒） | 60 km/h | 43.17 m | 2.59 s | 提醒 |
| 行车视频第 735 帧 | 72 km/h | 45.24 m | 2.26 s | 警告 |
| 内置样例 `samples/driving.jpg`（本机测试） | 72 km/h | 24.88 m | 1.24 s | 严重警告 |

Demo 使用[视频预览图](train_set/01_source/preview.png)、YOLO-World、Grounded-SAM 和 ZoeDepth。核对演示视频时，请看第一行。视频中的车速为 60 km/h，因此 TTC 约为 `43.17 ÷ (60 ÷ 3.6) = 2.59 秒`，页面显示黄色“提醒”。

在网页中选择内置行车样例、使用上面的模型组合并输入 72 km/h 时，请参考第三行。该结果来自本机 `dip` 环境（Python 3.8.20）。实验使用的[第 735 帧原图](train_set/02_detection/dino_tuned20/frames/frame_000735.jpg)可通过“上传本地图片”载入。输入画面会影响模型测距，车速也会影响 TTC 和预警等级。

### 如何读懂预警结果

行车模式需要使用 YOLO-World 或 Grounding DINO 确认前车。仅有传统候选区域、检测失败、目标不是汽车、车辆框无效或明显偏离画面前方、分割区域与车辆框不重合时，页面显示“未检测到有效前车”，不显示本帧车距、不计算 TTC、不触发报警。位置判断沿用候选排序的中心先验，允许偏移至两倍车道宽度参数。弯道及摄像头偏置可能影响判断。

已确认前车但缺少有效米制模型距离时，仍显示检测结果和几何距离，TTC 显示“不可用”。

行车模式直接显示针孔公式估算的几何距离，取消 30 m 上限。通用模式保留 0.05–30 m 范围。几何距离受目标高度、检测框和视场角影响。只有 Metric3D 或 ZoeDepth 返回有效的米制距离时，系统才使用目标掩膜内的有效深度中位数计算 TTC。传统深度和 Depth Anything V2 只表示相对远近，不能直接触发测距预警。

假设前车静止，本车匀速行驶，`TTC（秒）= 模型距离（米）÷（车速（km/h）÷ 3.6）`。TTC 低于 1.5 秒为严重警告，1.5 至不足 2.5 秒为警告，2.5 至不足 4 秒为提醒，达到或超过 4 秒时不报警。网页未应用离线雷达校准参数。该功能仅用于课程演示。

## 4. 文件与模型

| 路径 | 作用 |
| --- | --- |
| `launch_local.py` | 绑定本地端口并在服务就绪后打开浏览器 |
| `server.py` | 启动本地 HTTP 服务，提供网页、样例列表、模型状态和图片处理接口 |
| `pipeline.py` | 解析提示词，执行传统处理、前车筛选、测距及 TTC 分级 |
| `model_zoo.py` | 检查模型可用性，加载、缓存并调用模型 |
| `model_assist.py` | 封装 SAM2 和 Depth Anything V2 的 ONNX 推理 |
| `web/index.html`、`web/style.css`、`web/app.js` | 页面结构、样式、图片采集与结果展示 |
| `samples/` | 三张内置 JPG 图片；`ref/` 中的参考图不进入网页样例列表 |
| `models/` | 模型权重、配置、第三方代码和模型说明 |
| [train_set/results/](train_set/results/) | 红杯子、人物的传统处理结果及汇总指标 |
| [train_set/](train_set/README.md) | 通用场景结果、调参原视频、雷达记录、选车结果及校准与验收数据 |
| `weights/clip/ViT-B-32.pt` | YOLO-World 使用的 CLIP 文本编码器权重（约 354 MB），需单独下载 |
| `requirements.txt`、`run_demo.bat` | 依赖清单与 Windows 启动入口 |
| `generate_results.py` | 将红杯子和人物的处理结果导出到 `train_set/results/` |

下表路径均相对于 `models/`。请按[下载清单](../README.md)补齐所选模型的权重和依赖。

| 模型 | 所需文件 | 额外说明 |
| --- | --- | --- |
| Grounding DINO、ZoeDepth | `gdino_tiny/`、`zoedepth/` | 保留各自的配置和权重，依赖见第 3 节 |
| SAM2 | `sam2_tiny.encoder.onnx`、`sam2_tiny.decoder.onnx` | 两个文件缺一不可。Grounded-SAM 将文本检测器与 SAM2 组合使用 |
| Depth Anything V2 | `depth_anything_v2_vits.onnx` | 与 SAM2 共用 ONNX Runtime |
| Metric3D | `metric3d_vit_small.pth`、`_deps/metric3d_repo/` | 在第 3 节基础上安装 `python -m pip install mmengine==0.10.4 mmcv-lite==2.0.1 matplotlib` |
| YOLO-World | `yolov8s-worldv2.pt`、`_deps/CLIP-main/` | 检测权重和 CLIP 源码位于此处，文本编码器权重位于源代码根目录下的 `weights/clip/` |

### 使用 YOLO-World（可选）

请先下载 YOLO-World 检测权重和 CLIP 文本编码器权重。完成第 1 节的环境配置后，关闭服务，在“源代码”目录执行以下命令：

```bat
conda activate dip
python -m pip install ultralytics ./models/_deps/CLIP-main
run_demo.bat
```

首次安装 Python 依赖通常需要联网。安装完成后，在“行车”模式中将检测器切换为 YOLO-World。若要同时计算 TTC，请按第 3 节安装并选择 ZoeDepth，或使用已配置的 Metric3D。

请保持 `weights/` 与 `models/` 同级。若仍提示下载 CLIP 权重，请检查 Ultralytics 的 `weights_dir` 设置，确认其指向本项目的 `weights/` 目录，且其下存在 `clip/ViT-B-32.pt`。其他权重来源见[根目录说明](../README.md)。

## 5. 查看与复算行车实验

**直接查看**：[三种深度模型分段误差对比表](train_set/03_depth/zoedepth_recalibrated/model_comparison.tsv) 已随包提供，可用 Excel 打开。逐帧输入与雷达记录见 [37 帧配对索引](train_set/03_depth/frame_index.tsv)，原始视频与选车过程见 [train_set 资料说明](train_set/README.md)。

**重新计算**：在已安装基础依赖的环境中，从源代码目录执行 `python train_set/05_scripts/run_all.py`。程序会重新抽帧、核对雷达记录，并使用归档的模型观测值拟合参数。运行后才会生成 `train_set/rerun/model_comparison.tsv`。重新运行模型的步骤见[实验脚本说明](train_set/05_scripts/README.md)。

## 6. 批量导出与排查

随包提供 [红杯子结果](train_set/results/red_cup/)、[人物结果](train_set/results/person/) 和 [汇总指标](train_set/results/summary.json)。每个场景目录含输入图、处理过程图、最终结果及 `metrics.json`。如需重新生成，请在源代码目录执行以下命令，无需启动网页。

```bat
python generate_results.py
python generate_results.py --models --tag sam2_dav2
```

第一条使用传统方法，第二条需要先补齐模型文件，启用 SAM2 和 Depth Anything V2。脚本只处理红杯子和人物，会自动创建 `train_set/results/`，按样例保存 PNG 和 `metrics.json`，并生成汇总文件 `summary.json` 或 `summary_sam2_dav2.json`。重复运行相同标签会覆盖对应结果。

- **网页打不开**：确认终端仍在运行，并使用本地服务地址打开网页。如果启动器切换了端口，请使用新地址。
- **模型选项变灰**：在当前网页地址下访问 `/api/models`，查看对应模型的 `reason`，在启动服务的同一环境中补齐依赖后重启。
- **有几何距离但没有 TTC**：检查车速、深度模型及页面中的模型运行提示。模型加载或推理失败时，系统可能回退到传统处理，几何距离不会代替模型距离触发报警。
