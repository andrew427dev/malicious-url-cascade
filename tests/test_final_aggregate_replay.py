import csv
import hashlib
import io
import json
import unittest
from zipfile import ZipFile

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if np is not None:
    from tools import verify_final_report_results as check


@unittest.skipIf(np is None, "Aggregate replay requires NumPy")
class AggregateReplayTests(unittest.TestCase):
    def test_manifest_pins_both_the_list_and_its_members(self):
        payload = b"original"
        manifest = json.dumps({"scores": hashlib.sha256(payload).hexdigest()}).encode()
        expected = hashlib.sha256(manifest).hexdigest()
        for saved, digest, error in [(payload, expected, None), (b"changed", expected, "File digest"),
                                     (payload, "wrong", "Unexpected SHA256")]:
            with self.subTest(saved=saved, digest=digest):
                stream = io.BytesIO()
                with ZipFile(stream, "w") as archive:
                    archive.writestr("scores", saved)
                    archive.writestr("SHA256.json", manifest)
                with ZipFile(stream) as archive:
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            check.verify_manifest(archive, digest)
                    else:
                        check.verify_manifest(archive, digest)

    def test_timing_uses_matched_repeats(self):
        rows = []
        for family in ("gru", "logistic", "boost"):
            policies = ("basic",) if family == "gru" else ("basic", "random", "boundary")
            times = (10, 100, 110) if family == "gru" else (9, 2, 100)
            for policy in policies:
                for index in range(30):
                    rows.append(dict(kind="test", main="True", family=family, policy=policy,
                                     repeat=index + 1, total_ms=times[index % 3]))
        summary = check.paired_times(rows[::-1], "test")
        self.assertEqual(summary["boost", "basic"], (30, 9, 10, 10))
        for invalid in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                check.paired_times(invalid, "test")

    def test_threshold_ties_and_fixed_random_seed(self):
        scores = dict(id=np.array(["z", "a"] + [f"item-{i}" for i in range(2, 21)]),
                      boost=np.array([.49, .49] + [.1] * 18 + [.5]),
                      y=np.ones(21), gru=np.ones(21))
        scores["gru"][17] = .5
        basic, boundary, random = list(check.policy_masks(scores, "boost", .5))
        self.assertEqual(np.flatnonzero(basic[1]).tolist(), [20])
        self.assertEqual(np.flatnonzero(boundary[1]).tolist(), [1, 20])
        self.assertEqual(np.flatnonzero(random[1]).tolist(), [17, 20])
        self.assertEqual((boundary[2], random[2], len(random[3]), random[3][0]), (1, 1, 30, 0))

    def test_changed_value_or_duplicate_published_row_fails(self):
        row = dict(split="random", family="boost", policy="basic", tp=3)
        published = dict(row, tp="3")
        check.compare([row], [published])
        for invalid in ([dict(published, tp="4")], [published, published], []):
            with self.assertRaises(ValueError):
                check.compare([row], invalid)

    def test_public_counts_reconcile_without_access_to_the_archives(self):
        with check.TABLE.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        keys = {(r["split"], r["family"], r["policy"]) for r in rows}
        self.assertEqual(len(rows), 14)
        for split in ("random", "domain"):
            gru = next(r for r in rows if r["split"] == split and r["family"] == "gru")
            self.assertIn((split, "gru", "basic"), keys)
            for family in ("logistic", "boost"):
                for policy in ("basic", "boundary", "random"):
                    self.assertIn((split, family, policy), keys)
            for row in (r for r in rows if r["split"] == split):
                tp, fp, tn, fn = (int(row[k]) for k in ("tp", "fp", "tn", "fn"))
                self.assertEqual(tp + fp + tn + fn, int(gru["test_urls"]))
                self.assertEqual(tp + fn, int(gru["malicious"]))
                self.assertEqual(int(row["additional_misses"]), int(gru["tp"]) - tp)
                self.assertEqual(int(row["repeats"]), 30)
