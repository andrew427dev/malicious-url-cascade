"""Verify the v3-3 primary point estimates from two original v1 archives."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from zipfile import BadZipFile, ZipFile

import numpy as np


TABLE = Path(__file__).resolve().parents[1] / "evidence/final-report-v3-3/primary-metrics.csv"
SCORE_MANIFEST = "698c17b39707427ccba5132a414e611cc025f33462b7561544b860313a5d1e01"
RESULT_MANIFEST = "09ef834776ab51ab445b1c67011411692d49efeb864aa5b8b0e4612d56b88e3c"
REPEATS = set(range(1, 31))


def verify_manifest(archive, expected):
    raw = archive.read("SHA256.json")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected SHA256.json in " + str(archive.filename))
    for name, digest in json.loads(raw).items():
        if hashlib.sha256(archive.read(name)).hexdigest() != digest:
            raise ValueError("File digest mismatch: " + name)


def paired_times(rows, kind):
    groups = defaultdict(dict)
    for row in rows:
        if row["kind"] != kind or row["main"] != "True":
            continue
        key = (row["family"], row["policy"])
        repeat, elapsed = int(row["repeat"]), float(row["total_ms"])
        if repeat in groups[key] or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"Invalid timing: {kind} {key} repeat {repeat}")
        groups[key][repeat] = elapsed
    keys = {("gru", "basic")} | {
        (family, policy) for family in ("logistic", "boost")
        for policy in ("basic", "random", "boundary")
    }
    if groups.keys() != keys or any(series.keys() != REPEATS for series in groups.values()):
        raise ValueError(f"Expected seven complete sets of 30 paired timings for {kind}")
    baseline = groups["gru", "basic"]
    summary = {}
    for key, series in groups.items():
        saved = [baseline[i] - series[i] for i in sorted(REPEATS)]
        percent = [100 * (baseline[i] - series[i]) / baseline[i] for i in sorted(REPEATS)]
        summary[key] = (len(series), median(series.values()), median(saved), median(percent))
    return summary


def policy_masks(scores, family, threshold):
    """Replay the recorded score/ID tie-break and SHA-256 random ranks."""
    ids = scores["id"]
    base = scores[family] >= threshold
    yield "basic", base, 0, ()
    candidates = np.flatnonzero(~base)
    budget = len(candidates) // 20
    order = np.lexsort((ids[candidates], -scores[family][candidates]))
    boundary = base.copy()
    boundary[candidates[order[:budget]]] = True
    yield "boundary", boundary, budget, ()
    recoverable = (scores["y"] == 1) & (scores["gru"] > 0.5)
    recovered = []
    random_mask = base.copy()
    for seed in range(30):
        selected = sorted(candidates, key=lambda i: (
            hashlib.sha256(f"{seed}|{ids[i]}".encode()).digest(), ids[i]
        ))[:budget]
        recovered.append(int(recoverable[selected].sum()))
        if seed == 0:
            random_mask[selected] = True
    yield "random", random_mask, budget, recovered


def result_row(split, family, policy, scores, mask, budget, seeds, timing):
    truth = scores["y"] == 1
    gru = scores["gru"] > 0.5
    pred = gru & mask
    tp, fp = int((pred & truth).sum()), int((pred & ~truth).sum())
    fn, tn = int((~pred & truth).sum()), int((~pred & ~truth).sum())
    repeats, total, saved, pct = timing
    return dict(
        split=split, family=family, policy=policy, test_urls=len(truth),
        malicious=tp + fn, tp=tp, fp=fp, tn=tn, fn=fn,
        additional_misses=int((truth & gru & ~mask).sum()),
        accuracy_pct=round(100 * (tp + tn) / len(truth), 2),
        recall_pct=round(100 * tp / (tp + fn), 2),
        fpr_pct=round(100 * fp / (fp + tn), 2),
        gru_call_pct=round(100 * float(mask.mean()), 1),
        repeats=repeats, batch_median_ms=round(total, 4),
        paired_saved_ms=round(saved, 4), paired_saved_pct=round(pct, 4),
        rechecked=budget,
        random_recovered_mean=round(float(mean(seeds)), 1) if seeds else "",
        random_recovered_min=min(seeds) if seeds else "",
        random_recovered_max=max(seeds) if seeds else "",
    )


def replay(predictions, measurements):
    verify_manifest(predictions, SCORE_MANIFEST)
    verify_manifest(measurements, RESULT_MANIFEST)
    rows = []
    for split in ("random", "domain"):
        kind = f"team-{split}-original"
        with measurements.open(f"timing-{split}.csv") as stream:
            timings = paired_times(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")), kind)
        settings = json.loads(measurements.read(f"{kind}/routing.json"))["families"]
        with np.load(io.BytesIO(predictions.read(f"{kind}/scores.npz")), allow_pickle=False) as data:
            scores = {name: data[name] for name in ("id", "y", "gru", "logistic", "boost")}
        all_rows = np.ones(len(scores["y"]), dtype=bool)
        rows.append(result_row(split, "gru", "basic", scores, all_rows, 0, (), timings["gru", "basic"]))
        for family in ("logistic", "boost"):
            for policy, mask, budget, seeds in policy_masks(scores, family, settings[family]["tau"]):
                rows.append(result_row(split, family, policy, scores, mask, budget, seeds,
                                       timings[family, policy]))
    basic = {(r["split"], r["family"]): r for r in rows if r["policy"] == "basic"}
    for row in rows:
        reference = basic[row["split"], row["family"]]
        row["recovered_malicious"] = row["tp"] - reference["tp"]
        row["new_false_positives"] = row["fp"] - reference["fp"]
    return rows


def compare(actual, expected):
    def key(row):
        return row["split"], row["family"], row["policy"]

    recorded = {key(row): row for row in expected}
    if len(expected) != len(recorded) or set(recorded) != {key(row) for row in actual}:
        raise ValueError("Unexpected, duplicate or missing configurations in the published table")
    for row in actual:
        published = recorded[key(row)]
        if set(row) != set(published):
            raise ValueError("Unexpected columns in the published table")
        for name, value in row.items():
            if str(value) != published[name]:
                raise ValueError(f"{key(row)} {name}: replay {value}, published {published[name]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="v1 ZIP containing the 14 score files")
    parser.add_argument("measurements", type=Path, help="v1 ZIP containing results and raw timings")
    args = parser.parse_args()
    try:
        with ZipFile(args.predictions) as scores, ZipFile(args.measurements) as results:
            rows = replay(scores, results)
        with TABLE.open(encoding="utf-8", newline="") as stream:
            compare(rows, list(csv.DictReader(stream)))
    except (OSError, BadZipFile, KeyError, ValueError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print("Verified 14 configurations and 420 timing records against the published table.")


if __name__ == "__main__":
    main()
