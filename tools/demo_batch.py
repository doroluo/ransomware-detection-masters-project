"""Compact terminal view of one M2 demo batch, optionally running fresh inference."""
import argparse
import csv
import gzip
import json
import random
from pathlib import Path
import subprocess
import sys
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]
ASM_ROOT = ROOT / "reports/ida_asm_mendeley_20261006"
CFG_ROOT = ROOT / "reports/google_drive_upload/2026-10-07/Mendeley_GNN_v1/cfg"


def select_files(kind, count, seed, samples):
    candidates = {}
    for name, folder, label in (("benign", "goodware", "0"), ("ransomware", "ransomware", "1")):
        if kind not in (name, "both"):
            continue
        for path in sorted((CFG_ROOT / folder / "test").rglob("*.jsonl.gz")):
            sha = path.name.removesuffix(".jsonl.gz")
            row = samples.get(sha, {})
            if row.get("label") == label and row.get("asm_file") and (ASM_ROOT / row["asm_file"]).is_file():
                candidates[sha] = path
    if not 1 <= count <= len(candidates):
        raise ValueError(f"Count must be between 1 and {len(candidates)} before CFG validation")
    paths = list(candidates.values())
    random.Random(seed).shuffle(paths)
    selected = []
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            if any(json.loads(line).get("record") == "function" for line in stream if line.strip()):
                selected.append(path)
        if len(selected) == count:
            return selected
    raise ValueError(f"Only {len(selected)} files have function records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--results", type=Path, help="Show completed JSONs in one batch folder")
    mode.add_argument("--cfg-dir", type=Path, help="Run M2 on each CFG in this folder")
    mode.add_argument("--benign", dest="kind", action="store_const", const="benign")
    mode.add_argument("--class", dest="kind", choices=("benign", "ransomware", "both"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--pipeline", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.kind:
        if args.seed is None or args.count is None:
            parser.error("Random selection requires --seed and --count")
        args.cfg_dir = CFG_ROOT
    elif args.seed is not None or args.count is not None:
        parser.error("--seed and --count require --class or --benign")
    if args.cfg_dir and not args.bundle:
        parser.error("--cfg-dir requires --bundle")
    with (ASM_ROOT / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = {row["sha256"]: row for row in csv.DictReader(stream)}
    folder = args.results or args.cfg_dir
    if args.kind:
        try:
            files = select_files(args.kind, args.count, args.seed, samples)
        except ValueError as error:
            parser.error(str(error))
        print(f"Test files: {len(files)} | Class: {args.kind} | Seed: {args.seed}")
    else:
        files = sorted(folder.glob("*.json" if args.results else "*.jsonl.gz"))
    if not files:
        parser.error(f"No matching files in {folder}")
    if args.cfg_dir:
        output = ROOT / "reports" / datetime.now().strftime("m2_demo_%Y%m%d_%H%M%S_%f")
        output.mkdir()
        print(f"Results folder: {output}")
    correct = labeled = completed = 0
    print(f"{'sample_id':64} {'actual':12} {'prediction':12} {'score':>7} {'threshold':>10}", flush=True)
    for path in files:
        try:
            result_path = path
            if args.cfg_dir:
                sha = path.name.removesuffix(".jsonl.gz")
                listing = ASM_ROOT / samples[sha]["asm_file"]
                result_path = output / f"{sha}.json"
                command = [sys.executable, "-m", "experiments.demo.predict", "--model", "2",
                           "--cfg", str(path.resolve()), "--asm", str(listing), "--bundle",
                           str(args.bundle.resolve()), "--allow-known-sample", "--out", str(result_path)]
                run = subprocess.run(command, cwd=args.pipeline, capture_output=True, text=True)
                if run.returncode:
                    raise ValueError((run.stderr or run.stdout or "Inference failed").strip().splitlines()[-1])
            report = json.loads(result_path.read_text(encoding="utf-8"))
            sha = report["sample_id"]
            result = next((r for r in report["results"] if r["model"] == 2), None)
            if result is None:
                raise ValueError("Missing M2 result")
            prediction = result["prediction"]
            label = samples.get(sha, {}).get("label")
            actual = {"0": "benign", "1": "ransomware"}.get(label, "unknown")
            print(f"{sha:64} {actual:12} {prediction:12} {result['ransomware_score']!r:>7} {result['threshold']:10.2f}", flush=True)
            completed += 1
            if actual != "unknown":
                labeled += 1
                correct += prediction == actual
        except (KeyError, ValueError, OSError) as error:
            print(f"{path.name}: {error}", file=sys.stderr)
    accuracy = f"{correct}/{labeled} ({correct/labeled:.1%})" if labeled else "unavailable"
    print(f"M2 | Completed {completed}/{len(files)} | Run accuracy on labeled files: {accuracy}")
    return int(completed != len(files))


if __name__ == "__main__":
    sys.exit(main())
