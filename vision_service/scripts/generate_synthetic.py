from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.pipeline.synthetic import create_synthetic_pdf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", default="sample_data/generated/synthetic_canopies.pdf")
    parser.add_argument("--variant", choices=["multi", "hanger", "post", "cantilever", "none"], default="multi")
    args = parser.parse_args()
    output = create_synthetic_pdf(args.output, args.variant)
    print(output)


if __name__ == "__main__":
    main()
