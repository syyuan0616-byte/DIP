"""Combine recalculated summaries, never the archived summary as input."""

from common import OUT, DEPTH, FRESH, save, tsv

METHODS = [
    ("Depth Anything V2", "depth_anything_v2", {"扩样逆深度校准", "扩样逆深度与车框宽度融合"}),
    ("Metric3D", "metric3d", {"雷达比例校准"}),
    ("ZoeDepth", "zoedepth", {"雷达比例校准", "雷达线性校准", "按掩膜校正的雷达线性校准"}),
]


def main():
    combined = []
    for label, key, names in METHODS:
        rows = tsv(OUT / (key + "_recalibrated") / "acceptance_summary.tsv")
        if not combined:
            combined.append(["模型"] + rows[0])
        combined.extend([[label] + row for row in rows[1:] if row[0] in names])
    if len(combined) != 25:
        raise ValueError("Expected six methods and four rows per method")
    save(OUT / "model_comparison.tsv", combined)
    if not FRESH:
        reference = tsv(DEPTH / "zoedepth_recalibrated/model_comparison.tsv")
        if combined != reference:
            raise ValueError("Differences from archive. Check rerun/model_comparison.tsv")
        print("All 24 method/range rows match the archived comparison.")
    print(OUT / "model_comparison.tsv")


if __name__ == "__main__":
    main()
