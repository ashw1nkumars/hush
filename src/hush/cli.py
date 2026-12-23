import argparse
from pathlib import Path

from hush import HOP, N_BINS, SAMPLE_RATE, WIN


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hush", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="print the fixed signal parameters")
    prep = sub.add_parser("prep", help="download, verify, extract and index the dataset")
    prep.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.command == "info":
        print(f"sample_rate={SAMPLE_RATE} window={WIN} hop={HOP} bins={N_BINS}")
    if args.command == "prep":
        from hush import data

        print(data.prep(args.data_dir))
    return 0
