"""Replay saved candidates, optionally run the current detector on the second sets."""

import argparse, ast, math
from collections import Counter
from common import DETECTION, ARCHIVE, OUT, ROOT, read_json, save, tsv


def hit(box, pt):
    if not box:
        return False
    x, y, w, h = box
    return x <= pt[0] <= x + w and y <= pt[1] <= y + h


def infer(folder, rows, limit):
    import cv2, numpy as np, os

    os.chdir(ROOT)
    from pipeline import run_pipeline

    det, seg = (
        ("yolo_world", "grounded_sam")
        if folder.name == "new_selection20"
        else ("grounding_dino", "sam2")
    )
    for r in rows[:limit]:
        img = cv2.imdecode(np.fromfile(str(folder / "frames" / r[1]), np.uint8), 1)
        d = run_pipeline(
            img,
            "car",
            scene="driving",
            speed_kmh=50,
            detector=det,
            segmenter=seg,
            depth_mode="traditional",
        )
        if d["model_status"]["detector"] != det:
            raise RuntimeError(d["model_notes"])
        dest = OUT / "live" / folder.name / r[1]
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", d["images"]["detection"])[1].tofile(str(dest))
        yield [
            int(r[0]),
            d["selected_detection_bbox_original"],
            d["bbox_original"],
            d["model_status"]["segmenter"],
            d["detection_candidates"],
        ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--live", choices=["new_selection20", "dino_tuned20"])
    p.add_argument("--limit", type=int, default=20, choices=range(1, 21))
    args = p.parse_args()
    for name in [args.live] if args.live else ["dino_baseline20", "dino_tuned20", "new_selection20"]:
        folder = DETECTION / name
        review = tsv(folder / "selection_review.tsv")[1:]
        points = {int(r[0]): ast.literal_eval(r[2]) if r[2] else None for r in review}
        records = (
            list(infer(folder, review, args.limit))
            if args.live
            else read_json(ARCHIVE / (name + ".json"))
        )
        out = [["帧号", "检测框", "最终框", "分割方法", "候选数量", "判定"]]
        for i, box, final, seg, boxes, *_ in records:
            q = points[i]
            if not q:
                label = "无法确认"
            elif hit(box, q):
                label = "选中前车" if hit(final, q) else "选中前车，但分割框偏离"
            elif any(hit(c["bbox_original"], q) for c in boxes):
                label = "有前车候选但选错"
            else:
                label = "未找到前车候选"
            out.append([i, box, final, seg, len(boxes), label])
        save(OUT / ("live" if args.live else "detection") / (name + ".tsv"), out)
        print(name, Counter(r[-1] for r in out[1:]))
        if name != "dino_baseline20":
            continue
        # Score detection boxes only. A new ranking cannot reuse the old segmentation.
        sweep = [["车道基础宽度", "可判定且有候选的帧数", "检测框命中数", "命中帧号"]]
        for sigma in (0.025, 0.035, 0.045, 0.06, 0.08):
            hits = []
            total = 0
            for i, _, _, _, boxes, *_ in records:
                if not points[i] or not boxes:
                    continue
                total += 1

                def score(c):
                    _, y, _, h = c["bbox_original"]
                    width = sigma + 0.24 * max(0, (y + h) / 874 - 0.43)
                    return c["score"] * math.exp(-0.5 * ((c["cx"] - 0.5) / width) ** 2)

                if hit(max(boxes, key=score)["bbox_original"], points[i]):
                    hits.append(i)
            sweep.append([sigma, total, len(hits), hits])
        save(OUT / "detection" / "lane_sweep.tsv", sweep)


if __name__ == "__main__":
    main()
