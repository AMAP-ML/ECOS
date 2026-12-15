"""Show the difference between observing and applying ECOS on synthetic inputs."""
import argparse
from pathlib import Path
from runpy import run_path

from ecos import calibrate_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sharpen", type=int, choices=(3, 5, 8), default=5,
        help="Strength of the synthetic input, independent of omega.",
    )
    args = parser.parse_args()
    # Reuse the same seeded batch as the CPU tests. No model weights are loaded.
    test_file = Path(__file__).resolve().parents[1] / "tests" / "test_entropy_flux.py"
    make_batch = run_path(str(test_file))["make_batch"]
    student, teacher, target, ids, mask = make_batch(seed=0, sharpen=float(args.sharpen))
    print(f"{len(target)} synthetic samples | seed 0 | sharpen {args.sharpen} | omega 1")
    for mode in ("observe", "project"):
        # Projection can modify its input, so preserve the original for comparison.
        result, stats = calibrate_target(
            student, teacher, target.clone().contiguous(), ids, mask, mask,
            mode=mode, omega=1.0, distributed=False,
        )
        if stats["solver_failed_count"]:
            raise RuntimeError("The calibration solver did not converge")
        changed = (result != target).flatten(1).any(dim=1).nonzero().flatten().tolist()
        print(f"{mode} | flagged {stats['unsafe_count']} | changed {changed}")


if __name__ == "__main__":
    main()
