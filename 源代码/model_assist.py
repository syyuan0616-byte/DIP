# -*- coding: utf-8 -*-
"""
模型辅助模块（可选）：Depth Anything V2 + SAM2 tiny，纯 ONNX 推理。

设计原则：
1. 传统流水线（pipeline.py）是主线，本模块只做“辅助增强”：
   - Depth Anything V2：提供数据驱动的相对深度图，用来替换/融合传统的
     Hough 地平线 + 透视梯度深度图；
   - SAM2 tiny：以传统方法得到的候选框换算成正负点提示，精修实例掩膜。
2. 全程可选：模型文件缺失、onnxruntime 未安装或推理出错时，自动返回 None，
   pipeline 会无缝回退到纯传统结果，Web Demo 不会崩。
3. 只依赖 onnxruntime + OpenCV + NumPy，不需要 PyTorch / 不需要联网 API，
   符合题目“不直接调用大模型 API”的约束。

模型来源（Apache-2.0）：
- Depth Anything V2 ViT-S ONNX:
  https://github.com/fabio-sim/Depth-Anything-ONNX/releases/tag/v2.0.0
- SAM2 tiny encoder/decoder ONNX:
  https://github.com/jakep72/labelme/releases/tag/SAM2
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

DEPTH_MODEL = MODEL_DIR / "depth_anything_v2_vits.onnx"
SAM_ENC_MODEL = MODEL_DIR / "sam2_tiny.encoder.onnx"
SAM_DEC_MODEL = MODEL_DIR / "sam2_tiny.decoder.onnx"

# 复用会话，避免每次请求都重新加载几百 MB 权重
_DEPTH_SESSION: Any = None
_SAM_ENC: Any = None
_SAM_DEC: Any = None
_SAM_ENC_SIZE: Tuple[int, int] = (1024, 1024)
_LOAD_FAILED: Dict[str, bool] = {}


def _ort():
    try:
        import onnxruntime as ort
        return ort
    except Exception:
        return None


# 下载完整时的最小合理大小（字节），用于排除下载中断的残缺文件
_MIN_SIZE = {DEPTH_MODEL: 90_000_000, SAM_ENC_MODEL: 130_000_000, SAM_DEC_MODEL: 18_000_000}


def _ready(path: Path) -> bool:
    try:
        return path.exists() and path.stat().st_size >= _MIN_SIZE.get(path, 1)
    except Exception:
        return False


def models_available() -> Dict[str, bool]:
    """检查三个模型文件是否完整下载且 onnxruntime 可用。"""
    ort = _ort()
    return {
        "onnxruntime": ort is not None,
        "depth_anything_v2": _ready(DEPTH_MODEL),
        "sam2": _ready(SAM_ENC_MODEL) and _ready(SAM_DEC_MODEL),
    }


def _session(path: Path, tag: str):
    global _LOAD_FAILED
    if _LOAD_FAILED.get(tag):
        return None
    ort = _ort()
    if ort is None or not _ready(path):
        _LOAD_FAILED[tag] = True
        return None
    try:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
    except Exception:
        _LOAD_FAILED[tag] = True
        return None


# ---------------------------------------------------------------------------
# Depth Anything V2：相对深度图
# ---------------------------------------------------------------------------

def _depth_preprocess(img_bgr: np.ndarray, fixed_hw: Optional[Tuple[int, int]] = None,
                      size: int = 518) -> np.ndarray:
    """BGR→RGB + ImageNet 归一化 + NCHW。

    静态模型必须喂固定尺寸（如 518×518）；动态模型则按 14 的倍数保持比例。
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if fixed_hw:
        new_w, new_h = fixed_hw
    else:
        h, w = rgb.shape[:2]
        scale = size / min(h, w)
        new_h = int(np.ceil(h * scale / 14) * 14)
        new_w = int(np.ceil(w * scale / 14) * 14)
    rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = (rgb - mean) / std
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


def _depth_input_hw(session) -> Optional[Tuple[int, int]]:
    """读取模型固定输入尺寸；动态 shape 返回 None。"""
    try:
        shape = session.get_inputs()[0].shape
        h, w = int(shape[2]), int(shape[3])
        if h > 0 and w > 0:
            return (w, h)
    except Exception:
        pass
    return None


def estimate_depth(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    """返回 0~1 归一化相对深度（值越大越近），失败返回 None。"""
    global _DEPTH_SESSION
    if _DEPTH_SESSION is None:
        _DEPTH_SESSION = _session(DEPTH_MODEL, "depth")
    if _DEPTH_SESSION is None:
        return None
    try:
        inp = _depth_preprocess(img_bgr, _depth_input_hw(_DEPTH_SESSION))
        name = _DEPTH_SESSION.get_inputs()[0].name
        raw = _DEPTH_SESSION.run(None, {name: inp})[0]
        # 输出 shape 为 (1, H, W)；raw[0] 才是深度图，不能写成 raw[0, 0]（那会取到一行）
        d = raw[0] if raw.ndim == 3 else raw
        h, w = img_bgr.shape[:2]
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        d = d.astype(np.float32)
        # 模型输出是 inverse depth（值越大越近），与我们的深度约定一致
        lo, hi = float(np.percentile(d, 2)), float(np.percentile(d, 98))
        if hi - lo < 1e-6:
            return None
        return np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# SAM2 tiny：按传统候选框提示精修掩膜
# ---------------------------------------------------------------------------

def _sam_init():
    global _SAM_ENC, _SAM_DEC, _SAM_ENC_SIZE
    if _SAM_ENC is None:
        _SAM_ENC = _session(SAM_ENC_MODEL, "sam_enc")
    if _SAM_DEC is None:
        _SAM_DEC = _session(SAM_DEC_MODEL, "sam_dec")
    if _SAM_ENC is None or _SAM_DEC is None:
        return False
    try:
        shape = _SAM_ENC.get_inputs()[0].shape
        _SAM_ENC_SIZE = (int(shape[3]), int(shape[2]))  # (W, H)
    except Exception:
        pass
    return True


def _sam_encode(img_bgr: np.ndarray):
    w, h = _SAM_ENC_SIZE
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = (rgb - mean) / std
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    names = [i.name for i in _SAM_ENC.get_inputs()]
    outs = _SAM_ENC.run(None, {names[0]: tensor})
    return outs[0], outs[1], outs[2]  # high_res_0, high_res_1, image_embed


def _box_to_points(bbox: Tuple[int, int, int, int], h: int, w: int):
    """把框换算成 4 个正点 + 4 个角外负点，符合 SAM2 point-prompt 接口。"""
    x, y, bw, bh = bbox
    cx, cy = x + bw / 2.0, y + bh / 2.0
    pts = np.array([
        [cx, cy],
        [x + bw * 0.3, y + bh * 0.3],
        [x + bw * 0.7, y + bh * 0.7],
        [x + bw * 0.3, y + bh * 0.7],
    ], dtype=np.float32)
    neg = np.array([
        [max(0, x - bw * 0.35), max(0, y - bh * 0.35)],
        [min(w - 1, x + bw * 1.35), max(0, y - bh * 0.35)],
        [max(0, x - bw * 0.35), min(h - 1, y + bh * 1.35)],
        [min(w - 1, x + bw * 1.35), min(h - 1, y + bh * 1.35)],
    ], dtype=np.float32)
    pts = np.vstack([pts, neg])
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float32)
    return pts, labels


def refine_mask(img_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    """用 SAM2 按框提示精修掩膜，返回 0/255 uint8 图；失败返回 None。"""
    if not _sam_init():
        return None
    try:
        h, w = img_bgr.shape[:2]
        feats0, feats1, embed = _sam_encode(img_bgr)
        pts, labels = _box_to_points(bbox, h, w)
        ew, eh = _SAM_ENC_SIZE
        pts[:, 0] = pts[:, 0] / w * ew
        pts[:, 1] = pts[:, 1] / h * eh
        pc = pts[None].astype(np.float32)
        pl = labels[None].astype(np.float32)
        num = pl.shape[1]
        mask_in = np.zeros((num, 1, eh // 4, ew // 4), dtype=np.float32)
        has_mask = np.array([0], dtype=np.float32)
        names = [i.name for i in _SAM_DEC.get_inputs()]
        feeds = [embed, feats0, feats1, pc, pl, mask_in, has_mask]
        outs = _SAM_DEC.run(None, {names[i]: feeds[i] for i in range(len(names))})
        masks, scores = outs[0][0], outs[1].squeeze()
        best = masks[int(np.argmax(scores))]
        m = cv2.resize(best, (w, h), interpolation=cv2.INTER_LINEAR)
        return (m > 0.0).astype(np.uint8) * 255
    except Exception:
        return None
