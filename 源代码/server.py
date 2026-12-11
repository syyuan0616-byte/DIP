# -*- coding: utf-8 -*-
"""
选题2 Demo 可视化界面后端。
只依赖 Python 标准库 + OpenCV/Numpy，避免安装额外 Web 框架。

运行： python server.py       然后浏览器打开 http://127.0.0.1:8000
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

from pipeline import encode_image, run_pipeline

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
SAMPLES = ROOT / "samples"
HOST = "127.0.0.1"
PORT = 8000


def _decode_image_ref(ref: str) -> np.ndarray:
    """把前端传来的图片引用解码为 BGR 图像。

    前端有两种形态：
    - data URL：``data:image/jpeg;base64,...``（本地上传、摄像头抓帧）
    - 静态路径：``/static/samples/red_cup.jpg``（点击内置示例图）
    """
    if not ref:
        raise ValueError("缺少图片数据")

    if ref.startswith("data:"):
        buf = base64.b64decode(ref.split(",", 1)[1])
    elif ref.startswith("/static/"):
        rel = ref[len("/static/"):].split("?", 1)[0]
        target = ROOT / rel if rel.startswith("samples/") else WEB / rel
        try:
            target.resolve().relative_to(ROOT.resolve())
        except ValueError:
            raise ValueError("非法的图片路径")
        if not target.is_file():
            raise ValueError("示例图片不存在")
        buf = target.read_bytes()
    else:
        raise ValueError("不支持的图片引用，请重新选择图片")

    arr = np.frombuffer(buf, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码图片，请确认上传的是有效图像文件")
    return img


class Handler(BaseHTTPRequestHandler):
    server_version = "DIP-Demo/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # type: ignore[name-defined]
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: dict, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/":
            path = "/index.html"
        if path == "/api/samples":
            order = {"red_cup": 0, "person": 1, "driving": 2}
            files = sorted(SAMPLES.glob("*.jpg"),
                           key=lambda p: (order.get(p.stem, 99), p.stem))
            items = [{"name": p.stem, "src": "/static/samples/" + p.name}
                     for p in files]
            return self._send_json({"samples": items})
        if path == "/api/models":
            try:
                import model_zoo
                return self._send_json(model_zoo.catalog())
            except Exception as exc:
                return self._send_json({"tasks": {}, "error": str(exc)})
        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            target = ROOT / rel if rel.startswith("samples/") else WEB / rel
            try:
                target.resolve().relative_to(ROOT.resolve())
            except ValueError:
                return self._send(403, b"forbidden", "text/plain")
            if not target.exists() or not target.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            return self._send(200, target.read_bytes(), ctype)
        target = WEB / path.lstrip("/")
        if not target.exists() or not target.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(str(target))[0] or "text/html; charset=utf-8"
        if ctype.startswith("text/"):
            ctype += "; charset=utf-8"
        return self._send(200, target.read_bytes(), ctype)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/process":
            return self._send(404, b"not found", "text/plain")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 40 * 1024 * 1024:
                return self._send_json({"error": "请求体为空或超过 40MB"}, 400)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            img = _decode_image_ref(payload.get("image", ""))
            prompt = payload.get("prompt") or "red cup"
            fov = float(payload.get("fov", 50.0))
            rh = payload.get("real_height")
            rh = float(rh) if rh not in (None, "") else None
            use_models = bool(payload.get("use_models", False))
            detector = str(payload.get("detector") or "traditional")
            segmenter = payload.get("segmenter")
            depth_mode = payload.get("depth")
            scene = str(payload.get("scene") or "general")
            sp = payload.get("speed_kmh")
            sp = float(sp) if sp not in (None, "") else None
            if scene == "driving" and (sp is None or sp <= 0):
                raise ValueError("行车场景需要填写有效车速（km/h）")
            result = run_pipeline(img, prompt, fov_deg=fov, real_height=rh,
                                  use_models=use_models, detector=detector,
                                  segmenter=segmenter, depth_mode=depth_mode,
                                  scene=scene, speed_kmh=sp)
            out = {k: v for k, v in result.items() if k != "images"}
            out["images"] = {k: encode_image(v) for k, v in result["images"].items()}
            return self._send_json(out)
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            return self._send_json({"error": str(exc)}, 500)


def main() -> None:
    print(f"Demo 已启动：http://{HOST}:{PORT}")
    print("按 Ctrl+C 退出")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
