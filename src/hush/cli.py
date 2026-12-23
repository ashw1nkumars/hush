import argparse

from hush import HOP, N_BINS, SAMPLE_RATE, WIN


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hush", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="print the fixed signal parameters")
    args = parser.parse_args(argv)
    if args.command == "info":
        print(f"sample_rate={SAMPLE_RATE} window={WIN} hop={HOP} bins={N_BINS}")
    return 0
