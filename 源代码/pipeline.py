# -*- coding: utf-8 -*-
"""
选题2：图像中的目标检测与距离感知 —— 核心处理流水线

设计原则（对应作业评分要求）：
1. 以传统图像处理方法为主线：颜色空间转换、阈值分割、形态学、边缘检测、
   连通域分析、GrabCut 图割分割、Hough 直线检测、针孔相机几何模型。
2. 不依赖任何深度学习模型或在线 API，全部过程可解释、可复现。
3. 输入为图像 + 自然语言类别描述（中英文均可），输出 Bounding Box、
   目标类别、置信度、实例掩膜、深度图、目标距离以及关键中间结果。

作者：数字图像处理课程作业
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import model_zoo

# ----------------------------------------------------------------------------
# 1. 自然语言提示解析
# ----------------------------------------------------------------------------

COLOR_DICT: Dict[str, List[Tuple[int, int]]] = {
    # HSV  hue 区间，红色跨 0 需要两段
    "red": [(0, 9), (172, 179)],
    "红": [(0, 9), (172, 179)],
    "orange": [(10, 25)], "橙": [(10, 25)],
    "yellow": [(22, 40)], "黄": [(22, 40)],
    "green": [(40, 88)], "绿": [(40, 88)],
    "cyan": [(88, 100)], "青": [(88, 100)],
    "blue": [(100, 130)], "蓝": [(100, 130)],
    "purple": [(130, 165)], "紫": [(130, 165)],
    "pink": [(160, 179), (0, 8)], "粉": [(160, 179), (0, 8)],
    "brown": [(8, 22)], "棕": [(8, 22)], "咖啡": [(8, 22)],
}

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "cup": ["cup", "mug", "杯子", "水杯", "马克杯", "茶杯"],
    "bottle": ["bottle", "瓶子", "水瓶", "饮料瓶"],
    "person": ["person", "people", "man", "woman", "boy", "girl", "人", "人物", "男生", "女生", "男人", "女人", "男孩", "女孩"],
    "cat": ["cat", "猫", "猫咪"],
    "dog": ["dog", "狗", "小狗"],
    "plant": ["plant", "pot", "花盆", "植物", "盆栽", "绿植"],
    "book": ["book", "书", "书本"],
    "phone": ["phone", "mobile", "手机"],
    "laptop": ["laptop", "computer", "电脑", "笔记本"],
    "chair": ["chair", "椅子"],
    "table": ["table", "桌子", "桌面"],
    "hat": ["hat", "帽子"],
    "ball": ["ball", "球"],
    "car": ["car", "汽车", "小车"],
}

# 常见目标的物理高度先验（米）。用户可在界面中覆盖。
CATEGORY_HEIGHT: Dict[str, float] = {
    "cup": 0.11, "bottle": 0.24, "person": 1.70, "cat": 0.28,
    "dog": 0.45, "plant": 0.32, "book": 0.24, "phone": 0.15,
    "laptop": 0.35, "chair": 0.90, "table": 0.75, "hat": 0.18,
    "ball": 0.22, "car": 1.50, "object": 0.20,
}

CATEGORY_CN: Dict[str, str] = {
    "cup": "杯子", "bottle": "瓶子", "person": "人", "cat": "猫", "dog": "狗",
    "plant": "盆栽", "book": "书", "phone": "手机", "laptop": "笔记本电脑",
    "chair": "椅子", "table": "桌子", "hat": "帽子", "ball": "球", "car": "汽车",
    "object": "目标",
}


def parse_prompt(prompt: str) -> Dict[str, Any]:
    """把自然语言提示拆成颜色、类别、属性三类语义。"""
    text = (prompt or "").strip().lower()
    colors: List[str] = []
    for name in COLOR_DICT:
        if name in text:
            if name not in colors:
                colors.append(name)
    category = "object"
    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(kw in text for kw in kws):
            # “戴帽子的人”优先取 person，而不是 hat
            if cat == "hat" and any(k in text for k in ["人", "person", "man", "woman", "boy", "girl"]):
                continue
            category = cat
            break
    attrs = {
        "hat": any(w in text for w in ["hat", "帽子", "戴帽"]),
        "on_table": any(w in text for w in ["table", "桌上", "桌子上", "桌面"]),
        "left": any(w in text for w in ["left", "左边", "左侧"]),
        "right": any(w in text for w in ["right", "右边", "右侧"]),
    }
    return {
        "raw": prompt or "",
        "colors": colors,
        "category": category,
        "category_cn": CATEGORY_CN.get(category, "目标"),
        "attrs": attrs,
        "is_person": category == "person",
    }


# ----------------------------------------------------------------------------
# 2. 传统图像处理工具函数
# ----------------------------------------------------------------------------

def _scale_to_limit(img: np.ndarray, limit: int = 1100) -> Tuple[np.ndarray, float]:
    """等比缩放，限制长边，兼顾速度与小目标精度。"""
    h, w = img.shape[:2]
    scale = min(1.0, limit / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def _color_mask(hsv: np.ndarray, color: str, sat_min: int = 60, val_min: int = 45) -> np.ndarray:
    # 红色需与木桌/肤色的橙棕色调区分，饱和度阈值更高；粉色例外
    if color in ("red", "红"):
        sat_min = max(sat_min, 110)
    if color in ("pink", "粉"):
        sat_min = max(sat_min, 80)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOR_DICT.get(color, []):
        mask |= cv2.inRange(hsv, (lo, sat_min, val_min), (hi, 255, 255))
    return mask


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    out = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k5, iterations=2)
    return out


def _largest_component(mask: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return np.zeros_like(mask), (0, 0, 0, 0)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[idx]
    comp = (labels == idx).astype(np.uint8) * 255
    # 填洞
    ff = comp.copy()
    mask_pad = np.pad(ff, 1, constant_values=0)
    cv2.floodFill(mask_pad, None, (0, 0), 255)
    holes = 255 - mask_pad[1:-1, 1:-1]
    comp = cv2.bitwise_or(comp, holes)
    return comp, (int(x), int(y), int(w), int(h))


def _edge_map(gray: np.ndarray) -> np.ndarray:
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 60, 160)


def _saliency_mask(img: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """无颜色提示时：Lab 局部颜色对比 + 梯度能量，Otsu 阈值得到显著区域。"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = cv2.GaussianBlur(lab, (0, 0), min(img.shape[:2]) / 12)
    contrast = np.linalg.norm(lab - bg, axis=2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 3)
    score = contrast / (contrast.max() + 1e-6) * 0.65 + grad / (grad.max() + 1e-6) * 0.35
    _, th = cv2.threshold((score * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def _grabcut_refine(img: np.ndarray, rect: Tuple[int, int, int, int],
                    prior_mask: Optional[np.ndarray] = None, iters: int = 5) -> np.ndarray:
    """基于颜色先验的 GrabCut 精分割（传统图割方法）。"""
    h, w = img.shape[:2]
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    x, y, bw, bh = rect
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + bw), min(h, y + bh)
    gc[y1:y2, x1:x2] = cv2.GC_PR_FGD
    if prior_mask is not None:
        gc[prior_mask > 0] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        pass
    fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    fg, _ = _largest_component(fg)
    return fg


def _confidence(mask: np.ndarray, bbox: Tuple[int, int, int, int],
                hsv: np.ndarray, edges: np.ndarray, is_color: bool) -> float:
    x, y, w, h = bbox
    roi = mask[y:y + h, x:x + w]
    if roi.size == 0:
        return 0.5
    fill = float(np.count_nonzero(roi)) / float(roi.size)
    # 颜色纯度：掩膜内像素的平均饱和度
    hsv_roi = hsv[y:y + h, x:x + w]
    sat = float(hsv_roi[:, :, 1][roi > 0].mean() / 255.0) if np.any(roi) else 0.0
    # 边缘吻合度：掩膜边界附近的梯度响应
    dil = cv2.dilate(roi, np.ones((5, 5), np.uint8))
    bd = (dil > 0) & (roi == 0)
    edge_score = float(edges[y:y + h, x:x + w][bd].mean() / 255.0) if np.any(bd) else 0.0
    # 尺寸合理性：过小目标置信度降低
    size_score = min(1.0, (w * h) / (0.01 * mask.size))
    if is_color:
        conf = 0.62 + 0.18 * sat + 0.10 * fill + 0.08 * edge_score + 0.02 * size_score
    else:
        conf = 0.60 + 0.18 * fill + 0.14 * edge_score + 0.08 * size_score
    return float(max(0.55, min(0.98, conf)))


def _find_face_skin(img: np.ndarray, hsv: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """传统肤色模型（YCrCb 阈值 + 连通域）定位人脸，作为级联检测器的替代。"""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    h, w = skin.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(skin, 8)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        cx = x + bw / 2.0
        if area < max(400, 0.008 * h * w) or bw < 25 or bh < 25:
            continue
        if not (0.2 * w < cx < 0.85 * w) or y > 0.65 * h:
            continue
        ratio = bw / float(bh)
        if not (0.45 < ratio < 1.8):
            continue
        score = area * (1.0 - abs(cx - 0.5 * w) / w)
        if best is None or score > best[0]:
            best = (score, x, y, bw, bh)
    if best is None:
        return None
    _, x, y, bw, bh = best
    # 肤色区域通常包含脸和脖子，取上部约 60% 作为人脸框
    return (int(x), int(y), int(bw), max(20, int(bh * 0.62)))


def _find_horizon(edges: np.ndarray, h: int, w: int) -> Tuple[int, List[Any]]:
    """Hough 直线检测桌面/窗台等近水平线，估计地平线位置。"""
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=max(30, w // 12),
                            minLineLength=w // 6, maxLineGap=25)
    ys: List[int] = []
    kept: List[Any] = []
    if lines is not None:
        lines = np.asarray(lines).reshape(-1, 4)
        for line in lines:
            x1, y1, x2, y2 = map(int, line)
            if abs(y2 - y1) <= max(3, abs(x2 - x1) * 0.12) and abs(x2 - x1) > w // 8:
                ys.append((y1 + y2) // 2)
                kept.append((x1, y1, x2, y2))
    horizon = int(np.median(ys)) if ys else int(h * 0.42)
    # 限制在合理范围，避免把近处桌面边缘误判成地平线
    horizon = max(int(h * 0.12), min(int(h * 0.62), horizon))
    return max(2, min(h - 3, horizon)), kept


def _make_depth_map(img: np.ndarray, gray: np.ndarray, mask: np.ndarray,
                    distance: float, horizon_y: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """单目深度图：地平线透视梯度 + 纹理梯度 + 目标尺度先验融合。"""
    h, w = gray.shape[:2]
    yy = np.linspace(0, h - 1, h, dtype=np.float32)[:, None]
    base = np.clip((yy - horizon_y) / max(1.0, h - horizon_y), 0.0, 1.0)
    base = np.repeat(base, w, axis=1)
    base = cv2.GaussianBlur(base, (0, 0), max(3.0, h / 70.0))

    # 纹理梯度：近处纹理细节更丰富
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    tex = cv2.GaussianBlur(np.abs(lap), (0, 0), max(3.0, h / 90.0))
    tex = tex / (tex.max() + 1e-6)
    depth = base * (0.88 + 0.12 * (1.0 - tex))

    # 目标区域使用针孔模型反推的相对深度（距离越小值越大）
    obj_level = float(1.0 / (1.0 + distance / 2.5))
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), max(3.0, h / 120.0))
    alpha = np.clip(alpha * 0.92, 0.0, 0.92)
    depth = depth * (1.0 - alpha) + obj_level * alpha
    depth = np.clip(cv2.GaussianBlur(depth, (0, 0), max(2.0, h / 160.0)), 0.0, 1.0)

    color = cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return depth, color, base


# ----------------------------------------------------------------------------
# 3. 主流程
# ----------------------------------------------------------------------------

def run_pipeline(image_bgr: np.ndarray, prompt: str, fov_deg: float = 50.0,
                 real_height: Optional[float] = None,
                 use_models: bool = False,
                 detector: str = "traditional",
                 segmenter: Optional[str] = None,
                 depth_mode: Optional[str] = None,
                 scene: str = "general",
                 speed_kmh: Optional[float] = None) -> Dict[str, Any]:
    """
    输入 BGR 图像与文本提示，返回全部可视化结果和数值指标。

    三路模型可独立选择（model_zoo.CATALOG）：
      detector  : traditional / yolo_world / grounding_dino
      segmenter : traditional / sam2 / grounded_sam
      depth_mode: traditional / depth_anything_v2 / zoedepth / metric3d
    通用场景允许回退传统结果。行车场景未确认前车时停止测距和预警。

    场景：
      general : 通用测距
      driving : 行车场景，需给出车速（km/h），返回 TTC 与分级风险
    """
    # 旧参数兼容：use_models 等价于“分割用 SAM2 + 深度用 Depth Anything V2”
    if segmenter is None:
        segmenter = "sam2" if use_models else "traditional"
    if depth_mode is None:
        depth_mode = "depth_anything_v2" if use_models else "traditional"

    info = parse_prompt(prompt)
    scene_key = "driving" if str(scene or "").lower() in ("driving", "drive", "行车") else "general"
    notes: List[str] = []
    timings: Dict[str, int] = {}
    model_status: Dict[str, Any] = {
        "detector": "traditional",
        "segmenter": "traditional",
        "depth": "traditional",
    }
    img, scale = _scale_to_limit(image_bgr)
    h, w = img.shape[:2]

    # --- 预处理：双边滤波保边去噪 + 色彩空间转换 ---
    smooth = cv2.bilateralFilter(img, 5, 40, 40)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    edges = _edge_map(gray)

    # --- 候选区域生成 ---
    prior_mask = None
    is_color = bool(info["colors"])
    if is_color:
        for c in info["colors"]:
            m = _color_mask(hsv, c)
            prior_mask = m if prior_mask is None else cv2.bitwise_or(prior_mask, m)
        prior_mask = _clean_mask(prior_mask)
    elif info["category"] == "plant":
        prior_mask = _clean_mask(_color_mask(hsv, "green", sat_min=45, val_min=35))
        is_color = True
    else:
        prior_mask = _clean_mask(_saliency_mask(smooth, gray))

    # --- 人物分支：Haar 级联人脸检测 + 人体比例框 ---
    face_box = None
    hat_ok = False
    if info["is_person"]:
        # OpenCV 4.x 可使用 Haar 级联；5.x 移除了该接口，回退到传统肤色模型
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if hasattr(cv2, "CascadeClassifier") and __import__("os").path.exists(cascade_path):
            cascade = cv2.CascadeClassifier(cascade_path)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4,
                                             minSize=(max(18, h // 20), max(18, h // 20)))
            if len(faces):
                face_box = tuple(map(int, max(faces, key=lambda f: f[2] * f[3])))
        if face_box is None:
            face_box = _find_face_skin(smooth, hsv)
        if face_box is not None:
            fx, fy, fw, fh = face_box
            if info["attrs"]["hat"]:
                # 帽檐/帽顶区域：眼睛连线以上，检测非肤色且边缘丰富的带状区
                top = max(0, fy - int(fh * 0.55))
                band = gray[top:max(top + 5, fy + int(fh * 0.15)), fx:min(w, fx + fw)]
                hat_ok = bool(band.size and (band.std() > 18 or band.mean() < 120))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(prior_mask, 8)
    candidates: List[Dict[str, Any]] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < max(120, 0.0015 * h * w) or area > 0.75 * h * w:
            continue
        if bw < 12 or bh < 12:
            continue
        comp = (labels == i).astype(np.uint8) * 255
        cx = x + bw / 2.0
        score = area / float(h * w) * 0.55 + (1.0 - abs(cx - w / 2.0) / w) * 0.25
        if info["category"] == "cup":
            score += min(1.0, bh / max(1.0, h * 0.28)) * 0.20
        candidates.append({"rect": (int(x), int(y), int(bw), int(bh)), "area": int(area), "score": score})

    if face_box is not None:
        fx, fy, fw, fh = face_box
        bx = max(0, fx - int(fw * 0.32))
        by = max(0, fy - int(fh * (0.85 if info["attrs"]["hat"] else 0.45)))
        bw = min(w - bx, int(fw * 1.64))
        bh = min(h - by, int(fh * 3.0))
        candidates.insert(0, {"rect": (bx, by, bw, bh), "area": bw * bh, "score": 10.0})
        is_color = False

    if candidates:
        candidates.sort(key=lambda c: c["score"], reverse=True)
        rect = candidates[0]["rect"]
    else:
        # 兜底：取图像中心 60% 区域
        rect = (int(w * 0.2), int(h * 0.2), int(w * 0.6), int(h * 0.6))

    # --- 可选：开放词表检测器覆盖候选框（YOLO-World / Grounding DINO）---
    gc_prior = prior_mask if not info["is_person"] else None
    det_box_model = None
    det_conf_model = None
    det_label_model = None
    detection_candidates = []

    det_req = detector
    if segmenter == "grounded_sam" and detector == "traditional":
        # Grounded-SAM 的定义就是“文本检测 + SAM”，检测端必须换成文本检测器
        det_req = ("grounding_dino" if model_zoo.availability("grounding_dino")[0]
                   else "yolo_world")

    def no_lead(reason):
        # The central fallback rectangle is not evidence of a vehicle.
        message = "未检测到有效前车"
        return {
            "scene": "driving", "lead_valid": False, "message": message,
            "prompt": info, "category": None, "category_cn": None,
            "bbox": None, "bbox_original": None, "confidence": None,
            "distance_m": None, "distance_model_m": None, "distance_source": None,
            "ttc_s": None, "ttc_distance_m": None, "ttc_source": None,
            "risk": {"level": "none", "label": "", "message": message, "color": "gray"},
            "model_status": model_status, "model_notes": notes + [reason],
            "timings_ms": timings, "selected_detection_bbox_original": None,
            "detection_candidates": [
                {**c, "bbox_original": [int(v / scale) for v in c["bbox"]]}
                for c in detection_candidates
            ],
            "images": {"input": image_bgr, "detection": image_bgr},
        }

    if scene_key == "driving":
        if info["category"] == "object" and "前车" in info["raw"]:
            info.update(category="car", category_cn=CATEGORY_CN["car"])
        if info["category"] != "car":
            return no_lead("请使用车辆提示词 car 或汽车。")
        if det_req == "traditional":
            return no_lead("请启用 YOLO-World 或 Grounding DINO 检测前车。")

    if det_req != "traditional":
        det = model_zoo.detect(smooth, info, det_req,
                               center_prior=(scene_key == "driving"))
        timings["detector"] = int(det.get("ms", 0))
        if scene_key == "driving":
            detection_candidates = det.get("candidates") or []
            if det.get("ok") or det.get("no_detection"):
                model_status["detector"] = det_req
            if not det.get("ok") or not det.get("bbox"):
                return no_lead(det.get("note") or "检测器没有返回车辆框。")
            label = str(det.get("label", "")).lower().strip(" .")
            score = det.get("conf")
            if "car" not in label.split() or score is None or not (0 < score <= 1):
                return no_lead("未获得可信的车辆类别和置信度。")
            dx, dy, dw, dh = det["bbox"]
            if dw < 4 or dh < 4 or dx < 0 or dy < 0 or dx + dw > w or dy + dh > h:
                return no_lead("车辆检测框无效。")
            # Ranking alone can still pick an adjacent car when our lane is empty.
            if abs(model_zoo.lane_offset((dx + dw / 2) / w, (dy + dh) / h)) > 2:
                return no_lead("候选车辆明显偏离前方区域。")
        if det.get("ok"):
            det_box_model = det["bbox"]
            rect = det_box_model
            det_conf_model = det.get("conf")
            det_label_model = det.get("label")
            model_status["detector"] = det_req
            gc_prior = None  # 模型框与传统颜色先验无关，GrabCut 只吃矩形
            notes.append("检测：%s" % det.get("note", det_req))
        else:
            notes.append("检测回退传统：%s" % det.get("note", "未知原因"))

    x, y, bw, bh = rect
    pad = int(max(4, 0.06 * max(bw, bh)))
    rect_pad = (max(0, x - pad), max(0, y - pad),
                min(w, x + bw + pad) - max(0, x - pad),
                min(h, y + bh + pad) - max(0, y - pad))

    mask = _grabcut_refine(smooth, rect_pad, gc_prior)
    if not np.any(mask):
        x1, y1 = rect_pad[0], rect_pad[1]
        mask = np.zeros((h, w), np.uint8)
        mask[y1:y1 + rect_pad[3], x1:x1 + rect_pad[2]] = 255
    mask = _clean_mask(mask)
    mask, _ = _largest_component(mask)
    ys, xs = np.where(mask > 0)
    if len(xs):
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
    else:
        x1, y1, x2, y2 = rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]
    bbox = (x1, y1, x2 - x1, y2 - y1)

    # --- 可选：SAM2 / Grounded-SAM 精修掩膜（传统 GrabCut 结果保留用于对比）---
    traditional_mask = mask.copy()
    traditional_bbox = bbox
    if segmenter != "traditional":
        seg_id = "sam2" if segmenter == "grounded_sam" else segmenter
        driving_prompt_box = (
            det_box_model
            if scene_key == "driving" and (
                segmenter == "grounded_sam" or model_status["detector"] == "grounding_dino"
            )
            else None
        )
        sres = model_zoo.segment(smooth, driving_prompt_box or bbox, seg_id)
        timings["segmenter"] = int(sres.get("ms", 0))
        if sres.get("ok"):
            sam_mask = _clean_mask(sres["mask"])
            sam_mask, _ = _largest_component(sam_mask)
            # 面积合理性保护：避免 SAM2 提示不佳时分割跑飞
            ratio = np.count_nonzero(sam_mask) / max(1, np.count_nonzero(mask))
            if driving_prompt_box is None:
                valid_sam_mask = 0.2 < ratio < 5.0
            else:
                sx, sy, sw, sh = driving_prompt_box
                inside = np.count_nonzero(sam_mask[sy:sy + sh, sx:sx + sw])
                area = np.count_nonzero(sam_mask)
                # Compare with the text detector's box even if GrabCut expanded.
                valid_sam_mask = (
                    inside >= 0.25 * sw * sh and inside >= 0.75 * area
                )
            if valid_sam_mask:
                mask = sam_mask
                ys, xs = np.where(mask > 0)
                if len(xs):
                    x1, x2 = int(xs.min()), int(xs.max()) + 1
                    y1, y2 = int(ys.min()), int(ys.max()) + 1
                    bbox = (x1, y1, x2 - x1, y2 - y1)
                model_status["segmenter"] = segmenter
                notes.append("分割：%s" % sres.get("note", segmenter))
            else:
                if driving_prompt_box is None:
                    notes.append("分割回退 GrabCut：掩膜面积异常（比值 %.2f）" % ratio)
                else:
                    notes.append("分割回退 GrabCut：SAM2 掩膜与前车检测框重合不足")
        else:
            notes.append("分割回退 GrabCut：%s" % sres.get("note", "未知原因"))

    if scene_key == "driving" and not np.any(mask[dy:dy + dh, dx:dx + dw]):
        return no_lead("分割区域与车辆检测框不重合。")

    if info["is_person"] and face_box is not None:
        # 人脸占检测框比例较小且框很高→全身；否则按上半身 0.78 m 先验
        face_ratio = face_box[3] / max(1.0, float(bbox[3]))
        body_height = 1.70 if (bbox[3] > h * 0.88 and face_ratio < 0.25) else 0.78
        default_h = body_height
    else:
        default_h = CATEGORY_HEIGHT.get(info["category"], 0.20)
    real_h = float(real_height) if real_height and float(real_height) > 0 else default_h

    confidence = _confidence(mask, bbox, hsv, edges, is_color and not info["is_person"])
    if info["attrs"]["hat"] and info["is_person"]:
        confidence = float(min(0.98, confidence + (0.03 if hat_ok else -0.05)))
    if det_conf_model is not None:
        # 检测器给了真 softmax 分数，就用它，比启发式打分更有说服力
        confidence = float(max(0.01, min(0.999, det_conf_model)))

    # --- 针孔模型距离估计： Z = fy * H_real / h_pixel ---
    fy = h / (2.0 * math.tan(math.radians(float(fov_deg)) / 2.0))
    h_px = max(6.0, float(bbox[3]))
    distance = float(fy * real_h / h_px)
    distance = max(0.05, distance)
    if scene_key == "general":
        distance = min(30.0, distance)

    # --- 深度图 ---
    horizon_y, hough_lines = _find_horizon(edges, h, w)
    depth, depth_color, depth_base = _make_depth_map(smooth, gray, mask, distance, horizon_y)

    # --- 可选：数据驱动深度图（相对或度量），与几何深度图并列展示 ---
    # 先于 TTC 计算，是因为行车场景的碰撞时间只使用度量模型的测距结果
    depth_model_color = None
    distance_model = None
    depth_kind = None
    if depth_mode != "traditional":
        dres = model_zoo.depth(smooth, depth_mode)
        timings["depth"] = int(dres.get("ms", 0))
        if dres.get("ok"):
            depth_kind = dres["kind"]
            depth_model_color = model_zoo.colorize_if_needed(dres["map"], dres["kind"])
            model_status["depth"] = depth_mode
            notes.append("深度：%s" % dres.get("note", depth_mode))
            if dres["kind"] == "metric":
                # 度量深度可直接读出目标距离：取掩膜内中位数，抗单点噪声
                sel = dres["map"][mask > 0]
                sel = sel[np.isfinite(sel) & (sel > 0)]
                if sel.size >= 20:
                    distance_model = float(np.median(sel))
        else:
            notes.append("深度回退传统：%s" % dres.get("note", "未知原因"))

    # --- 行车场景：碰撞时间 TTC = 目标距离 / 车速（假定前车静止或低速）---
    speed_val: Optional[float] = None
    if speed_kmh not in (None, ""):
        try:
            speed_val = float(speed_kmh)
        except (TypeError, ValueError):
            speed_val = None
    if speed_val is not None and (not math.isfinite(speed_val) or speed_val <= 0):
        speed_val = None
    lead_valid = scene_key == "driving" and det_box_model is not None
    ttc_distance = distance_model if lead_valid else None
    ttc_source = "model" if ttc_distance is not None else None

    ttc_s: Optional[float] = None
    risk: Dict[str, Any] = {"level": "none", "label": "", "message": "", "color": "gray"}
    if ttc_distance is not None and speed_val is not None:
        ttc_s = ttc_distance / (speed_val / 3.6)
        if ttc_s < 1.5:
            risk = {"level": "severe", "label": "严重警告",
                    "message": "您将要碰撞，请马上减速", "color": "red"}
        elif ttc_s < 2.5:
            risk = {"level": "warning", "label": "警告",
                    "message": "您与前车距离过近，请注意", "color": "orange"}
        elif ttc_s < 4.0:
            risk = {"level": "notice", "label": "提醒",
                    "message": "请保持车距", "color": "yellow"}
        else:
            risk = {"level": "safe", "label": "安全",
                    "message": "碰撞时间充足，保持当前车距", "color": "green"}
        risk["ttc_s"] = round(ttc_s, 2)
        risk["distance_m"] = round(ttc_distance, 2)
        risk["distance_source"] = ttc_source
        risk["threshold_s"] = 4.0

    # --- 可视化输出 ---
    det = smooth.copy()
    cv2.rectangle(det, (x1, y1), (x2, y2), (0, 0, 235), 2)
    # OpenCV Hershey fonts support the ASCII category keys. Keep category_cn for the web UI.
    label = f"{info['category']} {confidence:.2f}"
    if scene_key == "driving" and det_box_model is not None:
        for candidate in detection_candidates:
            cx, cy, cw, ch = candidate["bbox"]
            cv2.rectangle(det, (cx, cy), (cx + cw, cy + ch), (0, 215, 255), 2)
        sx, sy, sw, sh = det_box_model
        cv2.rectangle(det, (sx, sy), (sx + sw, sy + sh), (0, 190, 0), 3)
        cv2.rectangle(det, (x1, y1), (x2, y2), (0, 0, 235), 2)
        label = f"Selected {confidence:.2f}"
        cv2.putText(det, "Yellow: candidates  Green: selected  Red: final mask box",
                    (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
                    (255, 255, 255), 2, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_label, stroke = (0.55, 1) if scene_key == "driving" else (0.90, 2)
    (tw, th), baseline = cv2.getTextSize(label, font, scale_label, stroke)
    left = max(0, min(x1, w - tw - 12))
    top = max(0, y1 - th - baseline - 8)
    cv2.rectangle(det, (left, top), (left + tw + 12, top + th + baseline + 8), (0, 0, 235), -1)
    cv2.putText(det, label, (left + 6, top + th + 4), font, scale_label,
                (255, 255, 255), stroke, cv2.LINE_AA)

    seg = smooth.copy()
    overlay = seg.copy()
    overlay[mask > 0] = (80, 220, 90)
    seg = cv2.addWeighted(overlay, 0.48, seg, 0.52, 0)
    cv2.rectangle(seg, (x1, y1), (x2, y2), (0, 0, 235), 2)
    cv2.putText(seg, "Instance Mask", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2, cv2.LINE_AA)

    dist_img = smooth.copy()
    cv2.rectangle(dist_img, (x1, y1), (x2, y2), (0, 0, 235), 2)
    dist_lines = [f"Distance(geo): {distance:.2f} m"]
    if scene_key == "driving" and ttc_source == "model":
        dist_lines.append(f"TTC dist(model): {ttc_distance:.2f} m")
    box_h = 30 if len(dist_lines) == 1 else 54
    tx, ty = max(8, min(w - 236, x1)), max(8, y1 - box_h - 4)
    cv2.rectangle(dist_img, (tx, ty), (tx + 232, ty + box_h), (40, 40, 40), -1)
    for i, txt in enumerate(dist_lines):
        cv2.putText(dist_img, txt, (tx + 6, ty + 21 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    horizon_img = smooth.copy()
    for lx1, ly1, lx2, ly2 in hough_lines[:12]:
        cv2.line(horizon_img, (lx1, ly1), (lx2, ly2), (0, 255, 255), 1)
    cv2.line(horizon_img, (0, horizon_y), (w, horizon_y), (0, 0, 255), 2)
    cv2.putText(horizon_img, f"horizon y={horizon_y}", (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

    # 阶段图（灰度/伪彩）统一转 BGR，便于前端展示
    color_show = cv2.cvtColor(prior_mask, cv2.COLOR_GRAY2BGR)
    edges_show = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    gc_show = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    depth_base_show = cv2.applyColorMap((depth_base * 255).astype(np.uint8), cv2.COLORMAP_TURBO)

    # 还原到原图尺寸展示（前端显示用，不影响数值）
    def restore(im: np.ndarray) -> np.ndarray:
        if scale < 1.0:
            return cv2.resize(im, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        return im

    result = {
        "prompt": info,
        "bbox": [int(v) for v in bbox],
        "bbox_original": [int(v / scale) for v in bbox],
        "confidence": round(confidence, 3),
        "category": info["category"],
        "category_cn": info["category_cn"],
        "distance_m": round(distance, 3),
        "distance_model_m": (round(distance_model, 3) if distance_model is not None else None),
        "distance_source": "geometric",
        "scene": scene_key,
        "speed_kmh": (round(speed_val, 1)
                      if scene_key == "driving" and speed_val is not None else None),
        "ttc_s": (round(ttc_s, 3) if ttc_s is not None else None),
        "ttc_distance_m": (round(ttc_distance, 3) if ttc_distance is not None else None),
        "ttc_source": (ttc_source if scene_key == "driving" else None),
        "risk": risk,
        "real_height_m": round(real_h, 3),
        "fov_deg": float(fov_deg),
        "pixel_height": int(bbox[3]),
        "focal_px": round(fy, 1),
        "horizon_y": int(horizon_y / scale),
        "mask_area_px": int(np.count_nonzero(mask)),
        "hat_detected": bool(hat_ok),
        "model_status": model_status,
        "model_selection": {
            "detector": detector,
            "segmenter": segmenter,
            "depth": depth_mode,
        },
        "model_notes": notes,
        "timings_ms": timings,
        "depth_kind": depth_kind,
        "detector_label": det_label_model,
        "detection_candidates": [
            {**candidate, "bbox_original": [int(v / scale) for v in candidate["bbox"]]}
            for candidate in detection_candidates
        ],
        "selected_detection_bbox_original": (
            [int(v / scale) for v in det_box_model]
            if scene_key == "driving" and det_box_model is not None else None
        ),
        "use_models": bool(detector != "traditional" or segmenter != "traditional"
                           or depth_mode != "traditional"),
        "traditional_bbox": [int(v) for v in traditional_bbox],
        "traditional_mask_area_px": int(np.count_nonzero(traditional_mask)),
        "images": {
            "input": restore(smooth),
            "detection": restore(det),
            "segmentation": restore(seg),
            "depth": restore(depth_color),
            "distance": restore(dist_img),
            "color_mask": restore(color_show),
            "edges": restore(edges_show),
            "grabcut": restore(gc_show),
            "horizon": restore(horizon_img),
            "depth_base": restore(depth_base_show),
            "traditional_mask": restore(cv2.cvtColor(traditional_mask, cv2.COLOR_GRAY2BGR)),
        },
    }
    if scene_key == "driving":
        result["lead_valid"] = lead_valid
    if depth_model_color is not None:
        result["images"]["depth_model"] = restore(depth_model_color)
    return result



def encode_image(img_bgr: np.ndarray) -> str:
    """把 OpenCV 图像编码成前端可直接显示的 data URL。"""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("图像编码失败")
    import base64
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
