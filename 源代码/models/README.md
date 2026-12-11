# 本地模型与运行环境

本仓库不含模型权重及 Metric3D 网络源码。请按[根目录下载清单](../../README.md)补齐所需文件。请保留 `models/` 和 `weights/` 的相对位置。安装 Python 依赖通常需要联网，网页使用本地模型推理。只体验传统处理时，按[主说明](../README.md)第 1 节启动即可。

## 按需安装

以下命令在 Windows 的 Anaconda Prompt 中执行。先切换到包含 `server.py` 的**源代码根目录**，不要在 `models/` 内执行。新环境建议使用 Python 3.10。已有 `dip` 环境可以跳过第一行。

```bat
conda create -n dip python=3.10 -y
conda activate dip
python -m pip install -r requirements.txt
run_demo.bat --check
```

基础安装支持传统处理。补齐对应权重后可使用 SAM2 和 Depth Anything V2。若要复现第 735 帧的行车演示，继续安装 CPU 版 PyTorch、Grounding DINO 和 ZoeDepth 所需组件。

```bat
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.45.2 timm
```

需要其余模型时，在上一步基础上按需安装。第一行用于 YOLO-World，第二行用于 Metric3D。

```bat
python -m pip install ultralytics ./models/_deps/CLIP-main
python -m pip install mmengine==0.10.4 mmcv-lite==2.0.1 matplotlib
```

安装后重新运行 `run_demo.bat`。切换到行车模式时，页面可能优先选择 YOLO-World。要复现实验，请手动选择 Grounding DINO、SAM2、ZoeDepth，上传[第 735 帧](../train_set/02_detection/dino_tuned20/frames/frame_000735.jpg)，车速填 72 km/h。实验记录的读数为 45.24 m 和 2.26 s。其他输入的结果见[主说明第 3 节](../README.md)。

## 模型所需文件

下表的路径相对于本说明所在的 `models/` 目录。

| 功能 | 文件或目录 | 说明 |
| --- | --- | --- |
| YOLO-World | `yolov8s-worldv2.pt` | Ultralytics YOLO-World v2-S，配合下列文本编码器使用 |
| CLIP | `_deps/CLIP-main/`、`../weights/clip/ViT-B-32.pt` | Ultralytics CLIP 源码及 ViT-B/32 权重，两者均需保留 |
| Grounding DINO | `gdino_tiny/` | IDEA-Research/grounding-dino-tiny，保留模型、配置及分词器文件 |
| SAM2 | `sam2_tiny.encoder.onnx`、`sam2_tiny.decoder.onnx` | SAM2 Tiny 编码器和解码器，缺一不可 |
| Depth Anything V2 | `depth_anything_v2_vits.onnx` | ViT-S 相对深度，不能直接用于米制预警 |
| Metric3D | `metric3d_vit_small.pth`、`_deps/metric3d_repo/` | ViT-S 权重和本地网络定义。首次加载可能对本地仓库应用 CPU 兼容修改，请解压到可写目录 |
| ZoeDepth | `zoedepth/` | Intel/zoedepth-nyu-kitti，保留 model.safetensors 和两个配置文件 |

Grounded-SAM 是项目中将文本检测器与 SAM2 组合的选项，无需额外下载同名权重。只有 Metric3D 或 ZoeDepth 输出有效米制距离并输入正车速时，行车页面才计算 TTC。离线调参脚本不会改写网页中的模型参数。

## 排查步骤

1. 运行 `run_demo.bat --check`，核对解释器路径。该命令只检查基础后端和网页入口，不加载大模型。
2. 按启动窗口给出的地址打开网页，在同一地址后加 `/api/models` 查看各模型的 `available` 和 `reason`。接口检查依赖和主要文件，实际加载仍需点击“开始处理”并核对页面提示。
3. 如果出现 Torch 与 Torchvision 版本不匹配提示，请在新建的 Python 3.10 环境中使用上面的配套版本（2.4.1 和 0.19.1），避免混装。
4. 若 YOLO-World 仍尝试下载 CLIP，请从源代码目录启动，并确认 Ultralytics 的 `weights_dir` 指向源代码下的 `weights/`。若模型选项可选但推理回退，请核对终端报错、权重是否完整和 `python -m pip check` 的输出。
5. 有几何距离而无模型距离时，检查是否选用了相对深度，或模型加载失败。CPU 首次推理需要等待。复算分段统计可先运行[离线实验](../train_set/05_scripts/README.md)，无需安装全部模型。
