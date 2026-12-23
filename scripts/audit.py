import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix

from risk.data import ARCHIVE, verify
from risk.investigate import connect


def audit(archive, run):
    verify(archive)
    frozen = json.loads((run / "retrieval_cases.json").read_text())
    anchors = {case["anchor"] for case in frozen}
    release_senders = {tx: set() for tx in anchors}
    with zipfile.ZipFile(archive) as files:
        prefix = "elliptic_bitcoin_dataset/elliptic_txs_"
        with files.open(prefix + "edgelist.csv") as handle:
            for row in csv.DictReader(io.TextIOWrapper(handle)):
                target = int(row["txId2"])
                if target in anchors:
                    release_senders[target].add(int(row["txId1"]))
        with files.open(prefix + "classes.csv") as handle:
            labeled = {int(row["txId"]): row["class"] == "1"
                       for row in csv.DictReader(io.TextIOWrapper(handle)) if row["class"] in {"1", "2"}}
    for case in frozen:
        anchor = case["anchor"]
        oracle = release_senders[anchor]
        expected = set(case["gold"]) - {anchor}
        assert expected == oracle if case["intent"] == "incoming" else expected <= oracle
    artifact = json.loads((run / "metrics.json").read_text())
    selected = next(model for model in artifact["models"] if model["key"] == artifact["selected_model"])
    with connect(run / "graph.sqlite") as db:
        current = db.execute("SELECT tx, score, review FROM transaction_node WHERE score IS NOT NULL")
        verification = [(labeled[row["tx"]], row["score"], row["review"])
                        for row in current if row["tx"] in labeled]
        count = db.execute("SELECT count(*) FROM money_flow").fetchone()[0]
        assert count == artifact["split"]["edges"]
        later = db.execute("""
            SELECT count(*) FROM money_flow f JOIN transaction_node s ON s.tx=f.source
            JOIN transaction_node t ON t.tx=f.target WHERE s.step>t.step
        """).fetchone()[0]
        assert later == 0
        assert "label" not in {row["name"] for row in db.execute("PRAGMA table_info(transaction_node)")}
    y, p, review = zip(*verification)
    ap = average_precision_score(y, p)
    brier = brier_score_loss(y, p)
    confusion = confusion_matrix(y, review).tolist()
    assert len(y) == selected["test"]["n"]
    assert abs(ap - selected["test"]["ap"]) < 1e-12
    assert abs(brier - selected["test"]["brier"]) < 1e-12
    assert confusion == selected["test"]["confusion"]
    report = {"raw_csv_checked_cases": len(frozen), "scored_labeled_test_rows": len(y),
              "same_or_earlier_edges": count, "later_sender_edges": later,
              "average_precision": ap, "brier": brier, "confusion": confusion}
    (run / "audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", type=Path, default=ARCHIVE)
    cli.add_argument("--run", type=Path, default=Path("runs/elliptic"))
    arguments = cli.parse_args()
    audit(arguments.archive, arguments.run)
