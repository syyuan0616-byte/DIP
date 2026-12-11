# -*- coding: utf-8 -*-
"""
模型注册表：把作业推荐的 7 个模型做成"可插拔 + 可回退"的统一接口。

三类任务，各自独立选择：
  检测 detector  : traditional / yolo_world / grounding_dino
  分割 segmenter : traditional / sam2 / grounded_sam
  深度 depth     : traditional / depth_anything_v2 / metric3d / zoedepth

设计约束（对应作业"模型只作辅助"的要求）：
1. 每个后端都实现 available()，缺权重/缺依赖时返回 (False, 原因)，
   前端据此置灰，不会出现"点了没反应"；
2. 所有推理都包在 try/except 里，失败返回 ok=False，由 pipeline 回退传统结果；
3. 懒加载 + 进程内缓存，第一次调用才载入权重，避免启动就吃掉 1GB 内存；
4. 模型全部本地权重，不调用任何在线 API。
"""

from __future__ import annotations

import math

import importlib.util
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
HF_DIR = MODEL_DIR / "hf"          # transformers 权重缓存（可指向 hf-mirror 下载）
TORCH_HUB = MODEL_DIR / "torch_hub"

# ---------------------------------------------------------------------------
# 一、目录：前端下拉框的数据源
# ---------------------------------------------------------------------------

CATALOG: Dict[str, List[Dict[str, Any]]] = {
    "detector": [
        {
            "id": "traditional",
            "label": "传统方法（默认）",
            "brief": "HSV/YCrCb 阈值 + 显著性 + GrabCut",
            "detail": "颜色空间阈值、形态学、连通域、GrabCut 图割，全部可解释",
            "size_mb": 0,
            "ms": 1500,
            "kind": "traditional",
        },
        {
            "id": "yolo_world",
            "label": "YOLO-World",
            "brief": "开放词表检测，接近实时",
            "detail": "YOLOv8 检测头接 CLIP 文本嵌入，用类别名做开放词表检测",
            "size_mb": 26,
            "ms": 6000,
            "kind": "model",
        },
        {
            "id": "grounding_dino",
            "label": "Grounding DINO",
            "brief": "文本-图像跨模态，准但慢",
            "detail": "DINO 检测器 + BERT 文本编码器，支持自然语言长句",
            "size_mb": 694,
            "ms": 9000,
            "kind": "model",
        },
    ],
    "segmenter": [
        {
            "id": "traditional",
            "label": "传统方法（默认）",
            "brief": "GrabCut 图割",
            "detail": "以检测框为初始矩形、GMM 建模前景背景，最小割迭代求精",
            "size_mb": 0,
            "ms": 400,
            "kind": "traditional",
        },
        {
            "id": "sam2",
            "label": "SAM2",
            "brief": "提示式分割，掩膜边缘更细",
            "detail": "以检测框换算正负点提示，输出实例掩膜；不认类别，只认提示",
            "size_mb": 149,
            "ms": 2500,
            "kind": "model",
        },
        {
            "id": "grounded_sam",
            "label": "Grounded-SAM",
            "brief": "文本检测 + SAM2 掩膜",
            "detail": "Grounding DINO 用文本出框，再交给 SAM2 出掩膜，即两段拼装",
            "size_mb": 843,
            "ms": 10000,
            "kind": "model",
        },
    ],
    "depth": [
        {
            "id": "traditional",
            "label": "传统方法（默认）",
            "brief": "Hough 地平线 + 透视梯度",
            "detail": "用 Hough 检地平线定位消失点，按行号做透视梯度生成深度图",
            "size_mb": 0,
            "ms": 100,
            "kind": "traditional",
        },
        {
            "id": "depth_anything_v2",
            "label": "Depth Anything V2",
            "brief": "相对深度，无绝对尺度",
            "detail": "ViT-S ONNX，输出仿射不变的逆深度，只能看远近关系，不能直接出米",
            "size_mb": 95,
            "ms": 900,
            "kind": "relative",
        },
        {
            "id": "zoedepth",
            "label": "ZoeDepth",
            "brief": "度量深度，直接出米",
            "detail": "相对深度 + metric bins 头，NYU-KITTI 权重，输出绝对深度",
            "size_mb": 345,
            "ms": 2900,
            "kind": "metric",
        },
        {
            "id": "metric3d",
            "label": "Metric3D",
            "brief": "度量深度，跨相机泛化",
            "detail": "canonical camera space 变换消除焦距歧义，ViT-S 权重",
            "size_mb": 190,
            "ms": 2300,
            "kind": "metric",
        },
    ],
}

DETECTOR_IDS = [m["id"] for m in CATALOG["detector"]]
SEGMENTER_IDS = [m["id"] for m in CATALOG["segmenter"]]
DEPTH_IDS = [m["id"] for m in CATALOG["depth"]]

# ---------------------------------------------------------------------------
# 二、依赖与权重探测
# ---------------------------------------------------------------------------

WEIGHTS = {
    "yolo_world": MODEL_DIR / "yolov8s-worldv2.pt",
    "sam2_enc": MODEL_DIR / "sam2_tiny.encoder.onnx",
    "sam2_dec": MODEL_DIR / "sam2_tiny.decoder.onnx",
    "dav2": MODEL_DIR / "depth_anything_v2_vits.onnx",
}

_MIN_BYTES = {
    "yolo_world": 20_000_000,
    "sam2_enc": 130_000_000,
    "sam2_dec": 18_000_000,
    "dav2": 90_000_000,
}

HF_REPOS = {
    "grounding_dino": ("IDEA-Research/grounding-dino-tiny", 600_000_000),
    "zoedepth": ("Intel/zoedepth-nyu-kitti", 1_200_000_000),
}

# 直接把 HF 文件下到本地目录（比维护 cache 布局更直观，答辩时也好解释）
LOCAL_REPOS = {
    "grounding_dino": MODEL_DIR / "gdino_tiny",
    "zoedepth": MODEL_DIR / "zoedepth",
}


def _local_repo_ok(model_id: str) -> bool:
    need = HF_REPOS[model_id][1]
    f = LOCAL_REPOS[model_id] / "model.safetensors"
    try:
        return f.exists() and f.stat().st_size >= need
    except Exception:
        return False


def _repo_ref(model_id: str) -> str:
    """权重来源：优先本地目录，其次 HF 仓库名（配合 cache_dir 使用）。"""
    if _local_repo_ok(model_id):
        return str(LOCAL_REPOS[model_id])
    return HF_REPOS[model_id][0]


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


def _file_ok(key: str) -> bool:
    p = WEIGHTS[key]
    try:
        return p.exists() and p.stat().st_size >= _MIN_BYTES[key]
    except Exception:
        return False


def _hf_ok(repo: str, min_bytes: int) -> Tuple[bool, str]:
    """检查 transformers 权重是否已缓存到本地（不联网）。"""
    org, name = repo.split("/")
    root = HF_DIR / f"models--{org}--{name}"
    if not root.exists():
        return False, "权重未下载"
    total = 0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except Exception:
                pass
    if total < min_bytes:
        return False, "权重不完整（%d MB）" % (total // 1_000_000)
    return True, ""


def availability(model_id: str) -> Tuple[bool, str]:
    """返回 (是否可用, 不可用原因)。必须永不抛异常。"""
    try:
        if model_id == "traditional":
            return True, ""
        if model_id == "yolo_world":
            if not _has("ultralytics"):
                return False, "未安装 ultralytics"
            if not _has("clip"):
                return False, "未安装 CLIP 文本编码器"
            if not _file_ok("yolo_world"):
                return False, "权重 yolov8s-worldv2.pt 未下载"
            return True, ""
        if model_id == "grounding_dino":
            if not _has("transformers") or not _has("torch"):
                return False, "未安装 transformers/torch"
            if _local_repo_ok("grounding_dino"):
                return True, ""
            ok, why = _hf_ok(*HF_REPOS["grounding_dino"])
            return (True, "") if ok else (False, why)
        if model_id == "sam2":
            if not _has("onnxruntime"):
                return False, "未安装 onnxruntime"
            if not (_file_ok("sam2_enc") and _file_ok("sam2_dec")):
                return False, "SAM2 ONNX 权重不完整"
            return True, ""
        if model_id == "grounded_sam":
            ok_s, why_s = availability("sam2")
            if not ok_s:
                return False, "SAM2 不可用：" + why_s
            ok_g, _ = availability("grounding_dino")
            ok_y, _ = availability("yolo_world")
            if not (ok_g or ok_y):
                return False, "缺少文本检测器（DINO/YOLO-World）"
            return True, ""
        if model_id == "depth_anything_v2":
            if not _has("onnxruntime"):
                return False, "未安装 onnxruntime"
            return (True, "") if _file_ok("dav2") else (False, "ONNX 权重未下载")
        if model_id == "zoedepth":
            if not _has("transformers") or not _has("torch"):
                return False, "未安装 transformers/torch"
            if _local_repo_ok("zoedepth"):
                return True, ""
            ok, why = _hf_ok(*HF_REPOS["zoedepth"])
            return (True, "") if ok else (False, why)
        if model_id == "metric3d":
            if not _has("torch") or not _has("timm"):
                return False, "未安装 torch/timm"
            if not (MODEL_DIR / "metric3d_vit_small.pth").exists():
                return False, "权重 metric3d_vit_small.pth 未下载"
            if not (MODEL_DIR / "_deps" / "metric3d_repo" / "hubconf.py").exists():
                return False, "代码仓库未就绪"
            return True, ""
        return False, "未知模型"
    except Exception as exc:  # 探测本身不许把服务搞挂
        return False, "探测失败：%s" % exc


def _fmt_ms(ms: int) -> str:
    """把毫秒格式化成下拉框里显示的耗时，例如 2500 -> 2.5 s。"""
    return "%.1f s" % (ms / 1000.0)


def catalog() -> Dict[str, Any]:
    """给前端的完整目录：含可用性与原因。

    排序规则：传统方法固定第一（默认项），其余模型按实测耗时从快到慢。
    """
    out: Dict[str, Any] = {"tasks": {}, "env": {}}
    for task, items in CATALOG.items():
        rows = []
        for m in items:
            ok, why = availability(m["id"])
            row = dict(m)
            row["available"] = ok
            row["reason"] = why
            row["speed"] = _fmt_ms(row.get("ms", 0))
            rows.append(row)
        rows.sort(key=lambda r: (0 if r.get("kind") == "traditional" else 1,
                                 r.get("ms", 10 ** 9)))
        out["tasks"][task] = rows
    out["env"] = {
        "python": "%d.%d" % (__import__("sys").version_info[:2]),
        "ultralytics": _has("ultralytics"),
        "transformers": _has("transformers"),
        "onnxruntime": _has("onnxruntime"),
        "torch": _has("torch"),
    }
    return out


# ---------------------------------------------------------------------------
# 三、进程内缓存
# ---------------------------------------------------------------------------

_CACHE: Dict[str, Any] = {}
_FAILED: Dict[str, str] = {}
_LOAD_LOCK = __import__("threading").Lock()


def _get(key: str, loader):
    if key in _CACHE:
        return _CACHE[key]
    if key in _FAILED:
        return None
    # 服务是多线程的，防止两个请求同时加载同一份权重把内存打满
    with _LOAD_LOCK:
        if key in _CACHE:
            return _CACHE[key]
        if key in _FAILED:
            return None
        try:
            obj = loader()
            _CACHE[key] = obj
            return obj
        except Exception as exc:
            _FAILED[key] = str(exc)
            return None


# ---------------------------------------------------------------------------
# 四、检测后端
# ---------------------------------------------------------------------------

# 中文提示 → 英文类别（开放词表模型只认英文效果最好）
EN_CLASS: Dict[str, List[str]] = {
    "cup": ["cup"], "bottle": ["bottle"], "person": ["person"],
    "cat": ["cat"], "dog": ["dog"], "plant": ["potted plant"],
    "book": ["book"], "phone": ["cell phone"], "laptop": ["laptop"],
    "chair": ["chair"], "table": ["dining table"], "hat": ["hat"],
    "ball": ["ball"], "car": ["car"], "object": ["object"],
}

EN_COLOR = {
    "red": "red", "红": "red", "orange": "orange", "橙": "orange",
    "yellow": "yellow", "黄": "yellow", "green": "green", "绿": "green",
    "cyan": "cyan", "青": "cyan", "blue": "blue", "蓝": "blue",
    "purple": "purple", "紫": "purple", "pink": "pink", "粉": "pink",
    "brown": "brown", "棕": "brown", "咖啡": "brown",
}

# 提示里没解析出具体类别时的兜底词表（开放词表模型不能空着喂）
_FALLBACK_CLASSES = ["cup", "bottle", "person", "book", "cell phone", "chair"]


def build_classes(prompt_info: Dict[str, Any]) -> List[str]:
    """把解析后的提示转成开放词表的类别列表。"""
    cat = prompt_info.get("category", "object")
    base = EN_CLASS.get(cat, ["object"])
    if cat == "object":
        return list(_FALLBACK_CLASSES)
    colors = prompt_info.get("colors") or []
    out: List[str] = []
    for c in colors:
        en = EN_COLOR.get(c)
        if en:
            for b in base[:1]:
                out.append("%s %s" % (en, b))
    for b in base:
        if b not in out:
            out.append(b)
    return out


def _clip_bbox(x: float, y: float, w: float, h: float, W: int, H: int) -> Tuple[int, int, int, int]:
    x = max(0, min(W - 2, int(round(x))))
    y = max(0, min(H - 2, int(round(y))))
    w = max(2, min(W - x, int(round(w))))
    h = max(2, min(H - y, int(round(h))))
    return (x, y, w, h)


def lane_offset(cx: float, bottom: float) -> float:
    """Signed horizontal offset in units of the driving lane prior."""
    width = 0.035 + 0.24 * max(0.0, bottom - 0.43)
    return (cx - 0.50) / width


def _pick_best(boxes: List[Dict[str, Any]],
               driving_image_height: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Rank boxes by confidence, with a centered lane prior for driving images."""
    if not boxes:
        return None

    def rank(candidate: Dict[str, Any]) -> Tuple[float, float]:
        score = candidate["score"]
        if driving_image_height is not None:
            _, y, _, height = candidate["bbox"]
            # The corridor widens toward the bottom of the image.
            offset = lane_offset(candidate["cx"], (y + height) / driving_image_height)
            score *= math.exp(-0.5 * offset ** 2)
        return score, -abs(candidate["area_ratio"] - 0.05)

    return max(boxes, key=rank)


def _detect_yolo_world(img: np.ndarray, classes: List[str],
                       center_prior: bool = False) -> Dict[str, Any]:
    from ultralytics import YOLOWorld

    model = _get("yolo_world", lambda: YOLOWorld(str(WEIGHTS["yolo_world"])))
    if model is None:
        return {"ok": False, "note": "模型加载失败：" + _FAILED.get("yolo_world", "")}
    model.set_classes(classes)
    res = model.predict(img, conf=0.10 if center_prior else 0.15,
                        iou=0.45, imgsz=640, verbose=False)[0]
    H, W = img.shape[:2]
    cands = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        names = res.names
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            bw, bh = x2 - x1, y2 - y1
            if bw < 4 or bh < 4:
                continue
            cands.append({
                "bbox": _clip_bbox(x1, y1, bw, bh, W, H),
                "score": float(c),
                "label": names.get(int(k), classes[0] if classes else "object"),
                "area_ratio": float(bw * bh) / (W * H),
                "cx": float((x1 + x2) / 2.0 / W),
            })
    best = _pick_best(cands, H if center_prior else None)
    if best is None:
        return {"ok": False, "no_detection": True, "note": "YOLO-World 未检出目标（可降低阈值或换个提示词）"}
    return {"ok": True, "bbox": best["bbox"], "conf": best["score"],
            "candidates": cands, "label": best["label"], "note": "YOLO-World，类别：%s" % best["label"]}


_GDINO = {}


def _load_gdino():
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    repo = _repo_ref("grounding_dino")
    proc = AutoProcessor.from_pretrained(repo, cache_dir=str(HF_DIR), local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        repo, cache_dir=str(HF_DIR), local_files_only=True
    )
    model.eval()
    return proc, model


def _detect_grounding_dino(img: np.ndarray, classes: List[str],
                           center_prior: bool = False) -> Dict[str, Any]:
    import torch

    pair = _get("gdino", _load_gdino)
    if pair is None:
        return {"ok": False, "note": "加载失败：" + _FAILED.get("gdino", "")}
    proc, model = pair
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    text = ". ".join(classes) + "."
    inputs = proc(images=rgb, text=text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    H, W = rgb.shape[:2]

    box_threshold = 0.22 if center_prior else 0.25
    results = None
    for kwargs in (
        {"box_threshold": box_threshold, "text_threshold": 0.20},
        {"threshold": box_threshold, "text_threshold": 0.20},
    ):
        try:
            results = proc.post_process_grounded_object_detection(
                outputs, inputs["input_ids"], target_sizes=[(H, W)], **kwargs
            )[0]
            break
        except TypeError:
            continue
    if results is None:
        return {"ok": False, "note": "后处理接口不兼容"}

    cands = []
    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        x1, y1, x2, y2 = [float(v) for v in box]
        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 4:
            continue
        cands.append({
            "bbox": _clip_bbox(x1, y1, bw, bh, W, H),
            "score": float(score),
            "label": str(label),
            "area_ratio": float(bw * bh) / (W * H),
            "cx": float((x1 + x2) / 2.0 / W),
        })
    best = _pick_best(cands, H if center_prior else None)
    if best is None:
        return {"ok": False, "no_detection": True, "note": "Grounding DINO 未检出目标（可换提示词或降阈值）"}
    return {"ok": True, "bbox": best["bbox"], "conf": best["score"],
            "candidates": cands, "label": best["label"], "note": "Grounding DINO，类别：%s" % best["label"]}


def detect(img_bgr: np.ndarray, prompt_info: Dict[str, Any],
           detector_id: str = "traditional",
           center_prior: bool = False) -> Dict[str, Any]:
    """统一检测入口；traditional 由 pipeline 自己处理，这里只接模型。"""
    t0 = time.time()
    if detector_id == "traditional":
        return {"ok": False, "note": "传统方法", "ms": 0}
    ok, why = availability(detector_id)
    if not ok:
        return {"ok": False, "note": why, "ms": 0}
    classes = build_classes(prompt_info)
    try:
        if detector_id == "yolo_world":
            r = _detect_yolo_world(img_bgr, classes, center_prior)
        elif detector_id == "grounding_dino":
            r = _detect_grounding_dino(img_bgr, classes, center_prior)
        else:
            r = {"ok": False, "note": "未知检测器"}
    except Exception as exc:
        r = {"ok": False, "note": "推理异常：%s" % exc}
    r["ms"] = int((time.time() - t0) * 1000)
    r["detector"] = detector_id
    r["classes"] = classes
    return r


# ---------------------------------------------------------------------------
# 五、分割后端
# ---------------------------------------------------------------------------

def segment(img_bgr: np.ndarray, bbox: Tuple[int, int, int, int],
            segmenter_id: str = "traditional") -> Dict[str, Any]:
    t0 = time.time()
    if segmenter_id == "traditional":
        return {"ok": False, "note": "传统 GrabCut", "ms": 0}
    ok, why = availability(segmenter_id)
    if not ok:
        return {"ok": False, "note": why, "ms": 0}
    try:
        import model_assist
        m = model_assist.refine_mask(img_bgr, bbox)
        if m is None or not np.any(m):
            return {"ok": False, "note": "SAM2 未返回有效掩膜", "ms": int((time.time() - t0) * 1000)}
        return {"ok": True, "mask": m, "note": "SAM2 tiny", "ms": int((time.time() - t0) * 1000)}
    except Exception as exc:
        return {"ok": False, "note": "推理异常：%s" % exc, "ms": int((time.time() - t0) * 1000)}


# ---------------------------------------------------------------------------
# 六、深度后端
# ---------------------------------------------------------------------------

def _colorize(d: np.ndarray) -> np.ndarray:
    lo, hi = float(np.percentile(d, 2)), float(np.percentile(d, 98))
    if hi - lo < 1e-9:
        lo, hi = float(d.min()), float(d.max()) + 1e-6
    norm = np.clip((d - lo) / (hi - lo), 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def _depth_zoedepth(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    repo = _repo_ref("zoedepth")
    pair = _get("zoedepth", lambda: (
        AutoImageProcessor.from_pretrained(repo, cache_dir=str(HF_DIR), local_files_only=True),
        AutoModelForDepthEstimation.from_pretrained(repo, cache_dir=str(HF_DIR), local_files_only=True).eval(),
    ))
    if pair is None:
        return None
    proc, model = pair
    inputs = proc(images=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
    pred = torch.nn.functional.interpolate(
        out.predicted_depth.unsqueeze(1), size=img_bgr.shape[:2],
        mode="bicubic", align_corners=False,
    ).squeeze().cpu().numpy()
    return pred.astype(np.float32)


def _depth_metric3d(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    import torch

    model = _get("metric3d", _load_metric3d)
    if model is None:
        return None
    h, w = img_bgr.shape[:2]
    # 与官方 demo 一致：短边缩放到 616，补到 14 的倍数
    scale = 616.0 / max(1.0, min(h, w))
    nh = int(round(h * scale / 14) * 14)
    nw = int(round(w * scale / 14) * 14)
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (nw, nh)), cv2.COLOR_BGR2RGB).astype(np.float32)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1)
    mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
    tensor = (tensor - mean) / std
    with torch.no_grad():
        pred = model.inference({"input": tensor.unsqueeze(0)})
    depth = pred[0] if isinstance(pred, (tuple, list)) else pred
    d = depth.squeeze().cpu().numpy().astype(np.float32)
    return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)


_DEV = '("cuda" if torch.cuda.is_available() else "cpu")'

_M3D_PATCH = [
    ("mono/model/backbones/ViT_DINO.py", "from mmcv.utils import Config", "from mmengine.config import Config"),
    ("mono/model/backbones/ViT_DINO_reg.py", "from mmcv.utils import Config", "from mmengine.config import Config"),
    ("mono/model/decode_heads/RAFTDepthNormalDPTDecoder5.py",
     "from mmcv.utils import Config", "from mmengine.config import Config"),
    # 官方代码把部分张量写死在 cuda 上，CPU 机器会直接断言失败
    ("mono/model/decode_heads/RAFTDepthNormalDPTDecoder5.py", 'device="cuda"', "device=" + _DEV),
    ("mono/model/decode_heads/HourGlassDecoder.py", "device='cuda'", "device=" + _DEV),
    ("mono/model/decode_heads/HourGlassDecoder.py", 'device="cuda"', "device=" + _DEV),
]


def _ensure_metric3d_patch(repo: Path) -> None:
    """Metric3D 只在几处引用了 mmcv.utils.Config，2.x 已移到 mmengine。

    这里做幂等替换，避免为了一个 Config 去编译完整的 mmcv。失败不影响主流程。
    """
    for rel, old, new in _M3D_PATCH:
        p = repo / rel
        try:
            s = p.read_text(encoding="utf-8")
            if old in s:
                p.write_text(s.replace(old, new), encoding="utf-8")
        except Exception:
            continue


def _load_metric3d():
    import torch
    repo = MODEL_DIR / "_deps" / "metric3d_repo"
    _ensure_metric3d_patch(repo)
    model = torch.hub.load(str(repo), "metric3d_vit_small", pretrain=False,
                           trust_repo=True, source="local")
    ckpt = MODEL_DIR / "metric3d_vit_small.pth"
    state = torch.load(str(ckpt), map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    return model.eval()


def depth(img_bgr: np.ndarray, depth_id: str = "traditional") -> Dict[str, Any]:
    """返回 {ok, map(浮点，越大越远), kind: relative/metric, note, ms}。"""
    t0 = time.time()
    if depth_id == "traditional":
        return {"ok": False, "note": "传统几何深度", "ms": 0}
    ok, why = availability(depth_id)
    if not ok:
        return {"ok": False, "note": why, "ms": 0}
    try:
        if depth_id == "depth_anything_v2":
            import model_assist
            inv = model_assist.estimate_depth(img_bgr)  # 0~1，值越大越近
            if inv is None:
                return {"ok": False, "note": "ONNX 推理失败", "ms": int((time.time() - t0) * 1000)}
            d = (1.0 - inv).astype(np.float32)          # 转成"值越大越远"
            return {"ok": True, "map": d, "kind": "relative",
                    "note": "相对深度（无绝对尺度）", "ms": int((time.time() - t0) * 1000)}
        if depth_id == "zoedepth":
            d = _depth_zoedepth(img_bgr)
            if d is None:
                return {"ok": False, "note": "加载失败", "ms": int((time.time() - t0) * 1000)}
            return {"ok": True, "map": d, "kind": "metric",
                    "note": "度量深度（米）", "ms": int((time.time() - t0) * 1000)}
        if depth_id == "metric3d":
            d = _depth_metric3d(img_bgr)
            if d is None:
                return {"ok": False, "note": "加载失败", "ms": int((time.time() - t0) * 1000)}
            # Metric3D 输出量纲为毫米，转米；中位数大于 50 说明还是毫米
            if float(np.median(d)) > 50.0:
                d = d / 1000.0
            return {"ok": True, "map": d, "kind": "metric",
                    "note": "度量深度（米）", "ms": int((time.time() - t0) * 1000)}
        return {"ok": False, "note": "未知深度模型", "ms": 0}
    except Exception as exc:
        return {"ok": False, "note": "推理异常：%s" % exc, "ms": int((time.time() - t0) * 1000)}


def colorize_if_needed(d: np.ndarray, kind: str) -> np.ndarray:
    """相对深度做归一化伪彩；度量深度按 0.2~8 m 截断后上色，保持可比较。

    注意取负号：与传统深度图（第 3 张图）统一成"近处暖色、远处冷色"的约定，
    否则两张图并排时颜色含义相反，容易误读。
    """
    if kind == "metric":
        d = np.clip(d, 0.2, 8.0)
    return _colorize(-d)
