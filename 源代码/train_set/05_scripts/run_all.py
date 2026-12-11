"""Run independent steps in fresh processes, preserving all archived results."""

import argparse, os, subprocess, sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--reinfer", action="store_true", help="Recompute observations with local model weights (slow)"
    )
    args = p.parse_args()
    scripts = Path(__file__).resolve().parent
    env = dict(
        os.environ, DIP_REINFER="1" if args.reinfer else "0", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1"
    )

    def run(name, *options):
        print("==", name, *options, flush=True)
        subprocess.run(
            [sys.executable, "-B", str(scripts / (name + ".py")), *options],
            cwd=scripts.parents[1],
            env=env,
            check=True,
        )

    run("extract_frames")
    run("radar_matching")
    run("detection_evaluation")
    run("compare_yolo")
    for name in ["depth_anything", "metric3d", "zoedepth"]:
        if args.reinfer:
            run("infer_depth", name)
        run(name + "_calibration")
    run("compare_models")


if __name__ == "__main__":
    main()
