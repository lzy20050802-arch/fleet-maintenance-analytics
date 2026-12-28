"""Create a validated schedule for customer-supplied probabilities and work orders."""

import argparse
from pathlib import Path

from src.intake import schedule_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("orders", "config", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("输出路径已存在且非空，请改用新的输出目录")
    try:
        summary, _, _, _, files = schedule_bytes(
            args.orders.read_bytes(), args.config.read_bytes()
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        with (args.out / name).open("xb") as f:
            f.write(content)
    print(
        f"已安排 {summary['scheduled']} 辆，待复核 {summary['unassigned']} 辆，结果位于 {args.out.resolve()}"
    )


if __name__ == "__main__":
    main()
