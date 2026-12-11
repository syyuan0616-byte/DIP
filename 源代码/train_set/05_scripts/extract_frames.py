"""Decode sequentially. Frame numbers are zero based, including the last frame 1199."""

import cv2
import numpy as np
from common import SOURCE, INDEX, OUT, DEPTH


def main():
    times = np.load(SOURCE / "global_pose/frame_times")
    cap = cv2.VideoCapture(str(SOURCE / "video.hevc"))
    found = set()
    try:
        for i in range(len(times)):
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f"HEVC decode failed at frame {i}. Check OpenCV/FFmpeg.")
            if i not in INDEX:
                continue
            rel = INDEX[i][2]
            if abs(float(times[i]) - float(INDEX[i][3])) > 1e-5:
                raise ValueError(f"Frame time mismatch: {i}")
            dest = OUT / "frames" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            encoded, jpg = cv2.imencode(".jpg", image)
            if not encoded:
                raise RuntimeError(f"JPEG encode failed: {i}")
            jpg.tofile(str(dest))
            if dest.read_bytes() != (DEPTH / rel).read_bytes():
                print("JPEG differs from archive (codec/version or input):", i)
            found.add(i)
    finally:
        cap.release()
    if found != set(INDEX):
        raise ValueError("Missing selected frames")
    print("Extracted", len(found), "frames from", len(times))


if __name__ == "__main__":
    main()
