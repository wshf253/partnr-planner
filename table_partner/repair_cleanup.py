"""Replay missing outcomes from a completed parallel forced run into a fresh directory."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp

from .cleanup_allocation import ACTIONS, PARTNERS, PARALLEL, isolated_trial, read_rows, summarize


def repair(source):
    output = Path(mkdtemp(prefix="cleanup-repaired-", dir=source.parent))
    print(f"Results: {output}", flush=True)
    all_rows = []
    for directory in sorted(source.glob("seed-*")):
        seed = int(directory.name.removeprefix("seed-"))
        rows = read_rows(directory)
        expected = {(d, p, a) for d in range(5, 9) for p in PARTNERS for a in ACTIONS}
        if (len(rows) != len(expected)
                or {(r["day"], r["partner"], r["condition"]) for r in rows} != expected
                or any(r["protocol"] != PARALLEL or r["phase"] != "forced" or r["seed"] != seed
                       or r["backend"] != "habitat" for r in rows)):
            raise ValueError(f"Expected a complete parallel forced run in {directory}")
        dest = output/directory.name
        dest.mkdir()
        dataset = dest/"episodes.json.gz"
        shutil.copyfile(directory/dataset.name, dataset)
        starts = {}
        for row in rows:
            if "start" in row and starts.setdefault(row["day"], row["start"]) != row["start"]:
                raise ValueError("Mismatched decision poses in source")
        with (dest/"episodes.jsonl").open("x") as log:
            for i, row in enumerate(rows):
                if not row["success"]:
                    print(f"Replay seed={seed} day={row['day']} {row['partner']} {row['condition']}", flush=True)
                    base = {k: row[k] for k in ("seed", "day", "phase", "condition", "backend", "protocol", "partner")}
                    base.update(success=False, original_error=row.get("error"))
                    row = isolated_trial(dict(row=base, dataset=str(dataset), memory=[],
                                              first=row["condition"], expected_start=starts[row["day"]]))
                    rows[i] = row
                log.write(json.dumps(row)+"\n")
                log.flush()
        (dest/"summary.json").write_text(json.dumps(summarize(rows), indent=2)+"\n")
        all_rows.extend(rows)
    if not all_rows:
        raise ValueError("Pass the forced run directory containing seed-* directories")
    summary = summarize(all_rows)
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    if summary["failed_trials"]:
        raise SystemExit(f"{summary['failed_trials']} failures remain; inspect {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    repair(parser.parse_args().source.resolve())
