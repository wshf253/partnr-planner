"""Recover the seed-17 cleanup dataset with the recorded Plate_2 handle gap."""
import argparse
import gzip
import json
from pathlib import Path


def repair(dataset):
    day = next(e for e in dataset["episodes"] if e["episode_id"] == "4")
    old, new = "Plate_2_:0001", "Plate_2_:0000"
    meta = day["info"]["table_partner"]
    templates = [s for s, _ in day["rigid_objs"]]
    if (meta.get("protocol") != "cleanup" or meta["objects"].get("p3") != old
            or templates.count("Plate_2.object_config.json") != 1):
        raise ValueError("Input does not match the affected day-5 cleanup episode")
    raw = json.dumps(day)
    if json.dumps(new) in raw or raw.count(json.dumps(old)) != 5:
        raise ValueError("Unexpected reference count or target handle already exists")
    dataset["episodes"][dataset["episodes"].index(day)] = json.loads(
        raw.replace(json.dumps(old), json.dumps(new)))
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.source, "rt") as src:
        data = repair(json.load(src))
    with gzip.open(args.output, "xt") as dst:
        json.dump(data, dst)
