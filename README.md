# 图像中的目标检测与距离感知

本仓库提供数字图像处理课程项目的网页源码、演示视频与实验数据。网页根据一张图片和一句目标描述，标出目标、分割轮廓并估计距离。行车模式还会筛选前车，根据模型测距和输入车速估算碰撞时间（TTC），给出分级提醒。该功能用于课程实验。

**项目仓库**  ·  [https://github.com/syyuan0616-byte/DIP](https://github.com/syyuan0616-byte/DIP)

## 先看哪些文件

| 入口 | 内容与用途 |
| --- | --- |
| [demo视频.mp4](demo视频.mp4) | 约 62 秒。依次演示红杯子、人物和行车场景，展示样例选择、本地图片上传、模型切换、检测框、分割掩膜、深度图和行车预警。约第 59 秒可查看前车距离和 TTC。 |
| [源代码/](源代码/) | 包含 Windows 启动脚本、Python 后端、网页、内置样例和实验脚本。运行步骤见[网站使用说明](源代码/README.md)，调参依据见[实验数据说明](源代码/train_set/README.md)。 |

## 如何运行

**播放 Demo 和查阅实验记录均无需安装模型。** 如需操作网页，请先克隆仓库，或选择 GitHub 页面上的 `Code → Download ZIP` 并解压，在 Windows 的 Anaconda Prompt 中进入 `源代码` 目录。首次安装可执行以下命令，已有合适的 Python 环境时可跳过创建环境的步骤。

```bat
conda create -n dip python=3.10 -y
conda activate dip
python -m pip install -r requirements.txt
run_demo.bat
```

网页打开后，选择“通用”中的“红杯子场景”或“人物场景”，三项模型均选“传统方法”，点击“开始处理”。两组样例的几何距离分别约为 0.24 m 和 0.92 m。下次可直接双击 `源代码/run_demo.bat`。如需指定解释器，运行 `run_demo.bat --select`。

## 未上传的模型文件与下载位置

本地运行环境中的 **8 个模型权重文件和 Metric3D 网络源码** 未上传到 GitHub。无需一次下载所有文件。**只复现第 735 帧的行车实验时，下载下表前四项即可**，再按[模型依赖说明](源代码/models/README.md)安装对应的 Python 库。其他模型可按需补充。

所有保存路径均相对于 `源代码/`。例如，ZoeDepth 的完整相对路径是 `源代码/models/zoedepth/model.safetensors`。请按表中最后一列保存，没有对应目录时先创建。Hugging Face 链接打开后，请点击文件页的下载按钮。

| 用途 | 公开来源 | 保存位置（含最终文件名） |
| --- | --- | --- |
| Grounding DINO 检测 | [IDEA-Research · model.safetensors](https://huggingface.co/IDEA-Research/grounding-dino-tiny/blob/main/model.safetensors)（约 689 MB） | `models/gdino_tiny/model.safetensors` |
| SAM2 编码器 | [sam2_hiera_tiny.encoder.onnx](https://github.com/jakep72/labelme/releases/download/SAM2/sam2_hiera_tiny.encoder.onnx)（约 134 MB） | `models/sam2_tiny.encoder.onnx` |
| SAM2 解码器 | [sam2_hiera_tiny.decoder.onnx](https://github.com/jakep72/labelme/releases/download/SAM2/sam2_hiera_tiny.decoder.onnx)（约 21 MB） | `models/sam2_tiny.decoder.onnx` |
| ZoeDepth 米制测距 | [Intel · model.safetensors](https://huggingface.co/Intel/zoedepth-nyu-kitti/blob/main/model.safetensors)（约 1.38 GB） | `models/zoedepth/model.safetensors` |
| YOLO-World 检测 | [Ultralytics · yolov8s-worldv2.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt)（约 26 MB） | `models/yolov8s-worldv2.pt` |
| YOLO-World 文本编码器 | [OpenAI CLIP · ViT-B-32.pt](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt)（约 354 MB） | `weights/clip/ViT-B-32.pt` |
| Depth Anything V2 相对深度 | [ViT-S ONNX](https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx)（约 99 MB） | `models/depth_anything_v2_vits.onnx` |
| Metric3D 米制测距 | [metric_depth_vit_small_800k.pth](https://huggingface.co/JUGGHM/Metric3D/blob/main/metric_depth_vit_small_800k.pth)（约 150 MB） | `models/metric3d_vit_small.pth` |
| Metric3D 网络源码 | [实验使用的上游版本](https://github.com/YvanYin/Metric3D/tree/eb5b6fac0dc155e4e52f576e304fbf11655ff339) · [源码 ZIP](https://github.com/YvanYin/Metric3D/archive/eb5b6fac0dc155e4e52f576e304fbf11655ff339.zip) | 解压并将目录改名为 `models/_deps/metric3d_repo/`，确保其下直接包含 `hubconf.py` |

- Grounding DINO 和 ZoeDepth 的权重同名，内容不同。请分别放入表中的两个目录，并保留仓库已有的配置文件。
- 两个 SAM2 文件需从文件名中去掉 `hiera_`。Metric3D 权重也要按表中路径重命名。
- `models/_deps/clip.zip` 是原始压缩包。[解压后的 CLIP 源码](源代码/models/_deps/CLIP-main/) 已上传，无需再下载该压缩包。安装产生的 `clip.egg-info/` 也无需手动补齐。
- Grounded-SAM 组合使用文本检测器与 SAM2，无需另找同名权重。Metric3D 需要同时补齐权重及网络源码，首次运行时请确保源码目录可写。

### 使用课程精简 ZIP 时

精简 ZIP 省略了配置和第三方源码。请先从仓库复制整个 [源代码/models/](源代码/models/) 目录，包括 [Grounding DINO 配置和分词文件](源代码/models/gdino_tiny/)、[ZoeDepth 配置](源代码/models/zoedepth/) 及 [CLIP 源码](源代码/models/_deps/CLIP-main/)，再按上表添加所需权重。直接使用 GitHub 仓库中的代码时，这些配置已经就位。

## 如何核对实验结果

| 想复现的内容 | 所需文件与操作 |
| --- | --- |
| 红杯子、人物传统处理 | 安装基础依赖，三项均选传统方法，无需模型权重。 |
| 第 735 帧行车测距 | 只需表中前 4 个权重文件。上传[第 735 帧](源代码/train_set/02_detection/dino_tuned20/frames/frame_000735.jpg)，选择 Grounding DINO、SAM2、ZoeDepth，车速填 72 km/h。实验记录为 45.24 m、2.26 s，触发“警告”。 |
| Demo 末尾的行车提醒 | 补齐 YOLO-World、CLIP、SAM2 两个文件和 ZoeDepth。上传[视频预览图](源代码/train_set/01_source/preview.png)，选择 YOLO-World、Grounded-SAM、ZoeDepth，车速填 60 km/h。视频记录为 43.17 m、2.59 s，触发“提醒”。 |

补齐文件并安装依赖后，重启网页服务。可访问本地网站的 `/api/models` 查看模型是否可用。启动脚本的 `--check` 只检查基础环境和网页入口。

行车模式未确认有效前车时，页面显示“未检测到有效前车”，本帧不测距、不计算 TTC、不报警。确认前车后，仍需有效的米制模型距离和正车速才能计算 TTC。该功能仅用于课程演示。

## 无需模型即可查看的实验材料

- [调参原视频及雷达记录](源代码/train_set/01_source/) · [37 帧雷达配对索引](源代码/train_set/03_depth/frame_index.tsv)
- [三种深度模型的分段误差对比](源代码/train_set/03_depth/zoedepth_recalibrated/model_comparison.tsv) · [选车复核表](源代码/train_set/02_detection/dino_tuned20/selection_review.tsv)
- [红杯子与人物实验结果](源代码/train_set/results/) · [离线复算脚本说明](源代码/train_set/05_scripts/README.md)
