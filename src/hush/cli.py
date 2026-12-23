import argparse
import json
from pathlib import Path

from hush import HOP, N_BINS, SAMPLE_RATE, WIN


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hush", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="print the fixed signal parameters")
    prep = sub.add_parser("prep", help="download, verify, extract and index the dataset")
    prep.add_argument("--data-dir", type=Path, default=None)
    ev = sub.add_parser("eval", help="PESQ, STOI and SI-SDR on the test set")
    ev.add_argument("--name", default="run")
    ev.add_argument("--ckpt", default="best.pt")
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--workers", type=int, default=4)
    ev.add_argument("--runs-dir", default="runs")
    ev.add_argument("--data-dir", type=Path, default=None)
    ex = sub.add_parser("export", help="write weights.bin and manifest.json for the Rust engine")
    ex.add_argument("--name", default="run")
    ex.add_argument("--ckpt", default="best.pt")
    ex.add_argument("--runs-dir", default="runs")
    ex.add_argument("--out", type=Path, default=None, help="default: <run>/export")
    tr = sub.add_parser("train", help="train the denoiser within a wall-clock budget")
    tr.add_argument("--name", default="run")
    tr.add_argument("--hours", type=float, default=4.0)
    tr.add_argument("--limit", type=int, default=None, help="use only N utterances")
    tr.add_argument("--device", default=None, help="mps or cpu (default: mps if present)")
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--workers", type=int, default=4)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--ckpt-minutes", type=float, default=10.0)
    tr.add_argument("--val-minutes", type=float, default=5.0)
    tr.add_argument("--runs-dir", default="runs")
    tr.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.command == "info":
        print(f"sample_rate={SAMPLE_RATE} window={WIN} hop={HOP} bins={N_BINS}")
    if args.command == "prep":
        from hush import data

        print(data.prep(args.data_dir))
    if args.command == "train":
        from hush import train

        cfg = train.TrainConfig(
            name=args.name,
            hours=args.hours,
            limit=args.limit,
            device=args.device,
            batch_size=args.batch_size,
            workers=args.workers,
            lr=args.lr,
            ckpt_minutes=args.ckpt_minutes,
            val_minutes=args.val_minutes,
            runs_dir=args.runs_dir,
        )
        train.train(cfg, data_dir=args.data_dir)
    if args.command == "eval":
        from hush import evaluate

        run = Path(args.runs_dir) / args.name
        result = evaluate.evaluate(run / args.ckpt, args.data_dir, args.limit, args.workers)
        evaluate.write_results(result, run / "results.json")
        print(json.dumps(result["metrics"], indent=1))
    if args.command == "export":
        from hush import evaluate, export

        run = Path(args.runs_dir) / args.name
        model, ck = evaluate.load_model(run / args.ckpt)
        cfg = json.loads((run / "config.json").read_text())["train"]
        label = (
            "smoke-test model, not fully trained"
            if cfg["limit"] is not None
            else f"trained for {ck['elapsed'] / 3600:.2f} h"
        )
        train = {
            "steps": ck["step"],
            "hours": round(ck["elapsed"] / 3600, 4),
            "limit": cfg["limit"],
        }
        print(export.export_model(model, args.out or run / "export", label, train))
    return 0
