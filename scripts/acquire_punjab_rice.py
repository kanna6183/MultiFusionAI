"""Download and align the Punjab rice real-data validation pilot."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.real_data import acquire_punjab_rice_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year-min", type=int, default=2017)
    parser.add_argument("--year-max", type=int, default=2022)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--temporal-steps", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    manifest, provenance = acquire_punjab_rice_manifest(
        year_min=args.year_min,
        year_max=args.year_max,
        workers=args.workers,
        patch_size=args.patch_size,
        temporal_steps=args.temporal_steps,
        timeout=args.timeout,
    )
    print(json.dumps(provenance, indent=2))
    print(f"Manifest saved with {len(manifest)} samples.")


if __name__ == "__main__":
    main()
