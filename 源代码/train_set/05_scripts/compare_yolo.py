"""Recompute the paired before/after YOLO comparison on the same 20 images."""

from common import OUT, DETECTION, ARCHIVE
import csv, json, statistics

(OUT / "detection").mkdir(exist_ok=True)
before = json.loads((ARCHIVE / "candidates20.json").read_text(encoding="utf8"))
after = json.loads((ARCHIVE / "tuned20.json").read_text(encoding="utf8"))
points = [
    (586, 406),
    (595, 399),
    (621, 384),
    (596, 385),
    None,
    (597, 386),
    (594, 399),
    (597, 388),
    (596, 359),
    (592, 379),
    (590, 395),
    (594, 395),
    (596, 394),
    (590, 403),
    (594, 418),
    (588, 416),
    (592, 396),
    (592, 396),
    (593, 397),
    (594, 396),
]
with (DETECTION / "candidates20/review.tsv").open(encoding="utf-8-sig") as f:
    refs = {int(r["原始帧号"]): r["雷达暂定距离（米）"] for r in csv.DictReader(f, delimiter="\t")}


def hit(box, point):
    if box is None or point is None:
        return False
    x, y, w, h = box
    return x <= point[0] <= x + w and y <= point[1] <= y + h


assert len(before) == len(after) == len(points) == 20
rows = []
for a, z, point in zip(before, after, points):
    i = z[0]
    assert a[:2] == z[:2] and z[5]["detector"] == "yolo_world" and z[5]["depth"] == "zoedepth"
    old_hit = hit(a[7], point)
    new_hit = hit(z[7], point)
    final_hit = hit(z[2], point)
    ref = float(refs[i]) if refs[i] and old_hit and new_hit and final_hit else None
    rows.append(
        [
            i,
            len(a[8]),
            len(z[8]),
            old_hit if point else None,
            new_hit if point else None,
            final_hit if point else None,
            a[7],
            z[7],
            z[2],
            z[5]["segmenter"],
            ref,
            a[3],
            z[3],
            round(abs(a[3] - ref), 3) if ref is not None else None,
            round(abs(z[3] - ref), 3) if ref is not None else None,
            " / ".join(z[9]),
        ]
    )
with (OUT / "detection/yolo_comparison.tsv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(
        [
            "原始帧号",
            "调整前候选数",
            "调整后候选数",
            "调整前选中前车",
            "调整后选中前车",
            "调整后最终框覆盖前车",
            "调整前检测框",
            "调整后检测框",
            "调整后最终框",
            "实际分割方法",
            "同帧雷达前向距离（米）",
            "调整前网站距离（米）",
            "调整后网站距离（米）",
            "调整前绝对误差（米）",
            "调整后绝对误差（米）",
            "网站备注",
        ]
    )
    w.writerows(rows)
for k in (3, 4, 5):
    print(k, sum(r[k] is True for r in rows))
measured = [r for r in rows if r[10] is not None]
print(
    "paired",
    len(measured),
    "old_mae",
    statistics.mean(r[13] for r in measured),
    "new_mae",
    statistics.mean(r[14] for r in measured),
)
print("sam", sum(r[9] == "grounded_sam" for r in rows))
