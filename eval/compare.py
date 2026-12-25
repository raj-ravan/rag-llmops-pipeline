"""Show metric deltas between two result files (default: oldest vs newest).

  python -m eval.compare [baseline.json tuned.json]
"""
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def main():
    if len(sys.argv) == 3:
        a, b = map(Path, sys.argv[1:])
    else:
        files = sorted(RESULTS.glob("*.json"))
        if len(files) < 2:
            raise SystemExit("need at least two result files")
        a, b = files[0], files[-1]
    ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
    print(f"{ra['run_id']}  ->  {rb['run_id']}")
    changed = {k: (ra['config'][k], rb['config'][k]) for k in ra['config'] if ra['config'][k] != rb['config'].get(k)}
    print("config changes:", changed or "none")
    for m, va in ra["scores"].items():
        vb = rb["scores"].get(m)
        if vb is not None:
            print(f"{m:32s} {va:>10} -> {vb:>10}  ({vb - va:+.4f})")


if __name__ == "__main__":
    main()
