"""
main.py
-------
Entry point – runs all four parts in sequence and saves all plots
to the `outputs/` directory.

Usage:
    python main.py [--part {1,2,3,4,all}]
"""

import argparse
import os
import time


def main():
    parser = argparse.ArgumentParser(description="Housing Price Regression Assignment")
    parser.add_argument(
        "--part",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Which part to run (default: all)",
    )
    args = parser.parse_args()

    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    t0 = time.time()

    if args.part in ("1", "all"):
        from part1_simple_regression import run_part1
        run_part1(output_dir=output_dir)

    if args.part in ("2", "all"):
        from part2_multiple_regression import run_part2
        run_part2(output_dir=output_dir)

    if args.part in ("3", "all"):
        from part3_polynomial_regression import run_part3
        run_part3(output_dir=output_dir)

    if args.part in ("4", "all"):
        from part4_comprehensive_analysis import run_part4
        run_part4(output_dir=output_dir)

    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"All done in {elapsed:.1f} s.  Plots saved to './{output_dir}/'")
    print("="*70)


if __name__ == "__main__":
    main()
