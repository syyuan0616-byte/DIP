# 图像中的目标检测与距离感知

数字图像处理课程大作业 · 孙伊元 · 1120240134

[实验报告](实验报告.pdf) · [演示视频](demo视频.mp4) · [网站运行说明](源代码/README.md) · [调参实验与雷达数据](源代码/train_set/README.md)

**只查看实验结果，无需下载模型。** GitHub 仓库包含网页源码、样例、实验报告、Demo、调参视频和实验记录。受文件体积及第三方仓库管理方式影响，部分模型文件按 [.gitignore](.gitignore) 排除。子目录说明中的“随包提供”指课程完整版，直接从 GitHub 下载的 ZIP 仍需按下文补齐所用模型。

## 未上传的文件在哪里找

**有完整版时**，打开约 2.89 GB 的 `1120240134-孙伊元.zip`，进入 `孙伊元-17322401-1120240134/源代码/`，将其中的 `models/` 和 `weights/` 复制到本项目的 [源代码](源代码/) 目录，合并同名文件夹即可。若只拿到精简版，请向提交者索取完整版，或使用下表的公开来源。完整版没有发布到本仓库的 Releases。

**只有 GitHub 版本时**，按需要下载下表中的文件。所有目标路径都从 `源代码/` 开始。若目录不存在，请先创建。点击 Hugging Face 文件页面中的下载按钮，避免把网页保存为权重。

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

## 按演示内容选择模型

| 想复现的内容 | 所需文件与操作 |
| --- | --- |
| 红杯子、人物传统处理 | 安装基础依赖，三项均选传统方法，无需模型权重。 |
| 报告第 4.3 节图 4、图 5 | 只需表中前 4 个权重文件。上传[第 735 帧](源代码/train_set/02_detection/dino_tuned20/frames/frame_000735.jpg)，选择 Grounding DINO、SAM2、ZoeDepth，车速填 72 km/h。报告记录为 45.24 m、2.26 s，触发“警告”。 |
| Demo 末尾的行车提醒 | 补齐 YOLO-World、CLIP、SAM2 两个文件和 ZoeDepth。上传[视频预览图](源代码/train_set/01_source/preview.png)，选择 YOLO-World、Grounded-SAM、ZoeDepth，车速填 60 km/h。视频记录为 43.17 m、2.59 s，触发“提醒”。 |

在 Windows 下进入 `源代码/`，按[安装与启动说明](源代码/README.md)配置基础环境，按[模型依赖说明](源代码/models/README.md)安装所选模型需要的 Python 库，再双击 `run_demo.bat`。启动后可访问本地网站的 `/api/models` 查看模型是否可用。启动脚本的 `--check` 只检查基础环境和网页入口。

行车模式未确认有效前车时，页面显示“未检测到有效前车”，本帧不测距、不计算 TTC、不报警。确认前车后，仍需有效的米制模型距离和正车速才能计算 TTC。该功能仅用于课程演示。

## 无需模型即可查看的实验材料

- [调参原视频及雷达记录](源代码/train_set/01_source/) · [37 帧雷达配对索引](源代码/train_set/03_depth/frame_index.tsv)
- [三种深度模型的分段误差对比](源代码/train_set/03_depth/zoedepth_recalibrated/model_comparison.tsv) · [选车复核表](源代码/train_set/02_detection/dino_tuned20/selection_review.tsv)
- [红杯子与人物实验结果](源代码/train_set/results/) · [离线复算脚本说明](源代码/train_set/05_scripts/README.md)
