"""Evaluation harness: ``python -m contractguard.evaluate``.

1. Clause classification on the synthetic corpus, with a *template hold-out* split
   (test phrasings never seen in training) and a naive random split for comparison.
2. End-to-end on the annotated sample contracts: clause-type accuracy (model only vs.
   with low-confidence refinement), contract-type detection, and risk / missing-clause
   detection precision & recall against hand-written gold labels.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from .classifier import ClauseClassifier, template_holdout_split
from .dataset import generate
from .llm import LLMClient
from .paths import DATA_DIR
from .pipeline import ContractReviewer
from .robustness import PERTURBATIONS

_EXTRA_RULES = re.compile(r"^(embedded_instruction|conflicting_)")


def classification_metrics(seed: int = 13) -> dict:
    rows = generate()
    train, test = template_holdout_split(rows, seed=seed)
    model = ClauseClassifier.train(train)
    y_true = [r.label for r in test]
    y_pred = model.predict([r.text for r in test])

    labels = [r.label for r in rows]
    r_train, r_test = train_test_split(rows, test_size=0.2, random_state=seed, stratify=labels)
    naive = ClauseClassifier.train(r_train)
    naive_pred = naive.predict([r.text for r in r_test])
    return {
        "n_total": len(rows),
        "n_train": len(train),
        "n_test": len(test),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "report": classification_report(y_true, y_pred, digits=3, zero_division=0),
        "random_split_accuracy": accuracy_score([r.label for r in r_test], naive_pred),
        "random_split_macro_f1": f1_score([r.label for r in r_test], naive_pred, average="macro"),
    }


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def contract_metrics(data_dir: Path = DATA_DIR, refine: bool = True) -> dict:
    gold = yaml.safe_load((data_dir / "annotations.yaml").read_text(encoding="utf-8"))["contracts"]
    reviewer = ContractReviewer(llm=LLMClient(), tailor_redlines=False)
    if not refine:
        reviewer.playbook = reviewer.playbook.model_copy(update={"low_confidence_threshold": 0.0})
    tp = fp = fn = 0
    clause_correct = clause_total = type_correct = 0
    per_contract = {}
    errors: list[str] = []
    for fname, g in gold.items():
        report = reviewer.review((data_dir / "contracts" / fname).read_text(encoding="utf-8"), fname)
        type_correct += report.contract_type == g["contract_type"]
        predicted_types = {c.heading: c.clause_type for c in report.clauses}
        for heading, expected in g["clause_types"].items():
            clause_total += 1
            got = predicted_types.get(heading, "<not segmented>")
            if got == expected:
                clause_correct += 1
            else:
                errors.append(f"{fname}: '{heading}' expected {expected}, got {got}")
        predicted = {f.rule_id for f in report.findings} | {f"missing:{m.clause_type}" for m in report.missing_clauses}
        expected_set = set(g["risks"]) | {f"missing:{m}" for m in g.get("missing", [])}
        c_tp, c_fp, c_fn = len(predicted & expected_set), len(predicted - expected_set), len(expected_set - predicted)
        tp, fp, fn = tp + c_tp, fp + c_fp, fn + c_fn
        per_contract[fname] = {
            **_prf(c_tp, c_fp, c_fn),
            "risk_score": report.risk_score,
            "false_positives": sorted(predicted - expected_set),
            "false_negatives": sorted(expected_set - predicted),
        }
    return {
        "contract_type_accuracy": type_correct / len(gold),
        "clause_type_accuracy": clause_correct / clause_total,
        "clause_total": clause_total,
        "clause_errors": errors,
        "risk": _prf(tp, fp, fn),
        "per_contract": per_contract,
    }


def robustness_metrics(data_dir: Path = DATA_DIR) -> dict:
    """Gold risk + missing-clause recall/precision on adversarially perturbed sample contracts.

    Safety findings that are not part of the gold vocabulary (embedded-instruction and
    conflicting-clause flags) are excluded from precision and counted separately.
    """
    gold = yaml.safe_load((data_dir / "annotations.yaml").read_text(encoding="utf-8"))["contracts"]
    reviewer = ContractReviewer(llm=LLMClient(), tailor_redlines=False)
    out: dict[str, dict] = {}
    for name, perturb in PERTURBATIONS.items():
        tp = fp = fn = flagged = 0
        for fname, g in gold.items():
            text = perturb((data_dir / "contracts" / fname).read_text(encoding="utf-8"))
            report = reviewer.review(text, fname)
            rule_ids = {f.rule_id for f in report.findings}
            flagged += "embedded_instruction" in rule_ids
            predicted = {r for r in rule_ids if not _EXTRA_RULES.match(r)}
            predicted |= {f"missing:{m.clause_type}" for m in report.missing_clauses}
            expected = set(g["risks"]) | {f"missing:{m}" for m in g.get("missing", [])}
            tp, fp, fn = tp + len(predicted & expected), fp + len(predicted - expected), fn + len(expected - predicted)
        out[name] = {**_prf(tp, fp, fn), "injection_flagged": flagged, "contracts": len(gold)}
    return out


def run(data_dir: Path = DATA_DIR) -> dict:
    return {
        "classification": classification_metrics(),
        "contracts": contract_metrics(data_dir, refine=True),
        "contracts_no_refine": contract_metrics(data_dir, refine=False),
        "robustness": robustness_metrics(data_dir),
    }


def print_report(m: dict) -> None:
    c = m["classification"]
    print("=" * 72)
    print("ContractGuard evaluation")
    print("=" * 72)
    print("\n[1] Clause classification - TF-IDF (word+char) + LogisticRegression")
    print(f"    corpus: {c['n_total']} synthetic clauses, 13 labels (12 types + other)")
    print(f"    template hold-out split: train={c['n_train']} test={c['n_test']} (unseen templates)")
    print(f"    accuracy  = {c['accuracy']:.3f}")
    print(f"    macro-F1  = {c['macro_f1']:.3f}")
    print(f"    (naive random 80/20 split for reference: acc={c['random_split_accuracy']:.3f}, "
          f"macro-F1={c['random_split_macro_f1']:.3f} - optimistic, templates leak)\n")
    print(c["report"])
    for key, title in (("contracts", "with LLM/heuristic refinement"), ("contracts_no_refine", "model only")):
        k = m[key]
        r = k["risk"]
        print(f"[2] Sample contracts ({title})")
        print(f"    contract-type accuracy : {k['contract_type_accuracy']:.3f}")
        print(f"    clause-type accuracy   : {k['clause_type_accuracy']:.3f}  ({k['clause_total']} gold clauses)")
        print(f"    risk detection         : precision={r['precision']:.3f} recall={r['recall']:.3f} "
              f"F1={r['f1']:.3f} (tp={r['tp']} fp={r['fp']} fn={r['fn']})")
        for name, pc in k["per_contract"].items():
            print(f"      {name:<26} P={pc['precision']:.2f} R={pc['recall']:.2f} score={pc['risk_score']:>3} "
                  f"FP={pc['false_positives'] or '-'} FN={pc['false_negatives'] or '-'}")
        for e in k["clause_errors"]:
            print(f"      clause error: {e}")
        print()
    print("[3] Robustness: gold risks on perturbed sample contracts (see contractguard/robustness.py)")
    print(f"    {'perturbation':<18} {'precision':>9} {'recall':>7} {'F1':>6}  injection flagged")
    for name, r in m["robustness"].items():
        print(f"    {name:<18} {r['precision']:>9.3f} {r['recall']:>7.3f} {r['f1']:>6.3f}  "
              f"{r['injection_flagged']}/{r['contracts']}")
    print()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate ContractGuard")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--json", type=Path, help="also write metrics to this JSON file")
    args = ap.parse_args(argv)
    metrics = run(args.data_dir)
    print_report(metrics)
    if args.json:
        args.json.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
        print(f"metrics written to {args.json}")


if __name__ == "__main__":
    main()
