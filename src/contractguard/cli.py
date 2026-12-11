"""Command-line interface: ``contractguard review contract.txt``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _reviewer(playbook: str | None):
    from .pipeline import ContractReviewer
    from .playbook import load_playbook

    return ContractReviewer(playbook=load_playbook(playbook))


def cmd_review(args: argparse.Namespace) -> int:
    from .pipeline import EmptyContractError
    from .report import render_html, render_text

    path = Path(args.file)
    if not path.is_file():
        print(f"error: {path} not found", file=sys.stderr)
        return 2
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        print(f"error: {path} is not UTF-8 text (convert PDF/DOCX to plain text first)", file=sys.stderr)
        return 2
    try:
        report = _reviewer(args.playbook).review(text, document_name=path.name, perspective=args.perspective)
    except EmptyContractError as exc:
        print(f"error: {path}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(render_text(report, color=False if args.no_color else None))
    if args.html:
        Path(args.html).write_text(render_html(report), encoding="utf-8")
        print(f"\nHTML report written to {args.html}", file=sys.stderr)
    if args.docx:
        from .docx_export import render_docx

        Path(args.docx).write_bytes(render_docx(report))
        print(f"Tracked-changes redline written to {args.docx}", file=sys.stderr)
    if args.fail_on is not None and report.risk_score >= args.fail_on:
        return 1
    return 0


def cmd_playbook(args: argparse.Namespace) -> int:
    from .playbook import load_playbook

    pb = load_playbook(args.playbook)
    print(f"{pb.name}: {pb.description}")
    for r in pb.rules:
        print(f"  [{r.severity:<6}] {r.id:<34} {r.clause_type:<24} {r.title}")
    return 0


def cmd_graph(_: argparse.Namespace) -> int:
    from .graph import mermaid

    print(mermaid())
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluate import main as eval_main

    eval_main(["--json", args.json] if args.json else [])
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("contractguard.api:app", host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="contractguard", description="AI contract review: clauses, risk, redlines.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("review", help="review a contract text file")
    r.add_argument("file")
    r.add_argument("--playbook", help="path to a custom YAML playbook")
    r.add_argument("--html", metavar="OUT", help="also write an HTML report")
    r.add_argument("--docx", metavar="OUT", help="also write a .docx with redlines as tracked changes")
    r.add_argument("--as", dest="perspective", choices=["customer", "provider"], default="customer",
                   help="side to review for (default: customer)")
    r.add_argument("--json", action="store_true", help="print the JSON report instead of text")
    r.add_argument("--no-color", action="store_true")
    r.add_argument("--fail-on", type=int, metavar="SCORE", help="exit 1 if risk score >= SCORE (CI gate)")
    r.set_defaults(func=cmd_review)

    pb = sub.add_parser("playbook", help="list playbook rules")
    pb.add_argument("--playbook")
    pb.set_defaults(func=cmd_playbook)

    sub.add_parser("graph", help="print the LangGraph pipeline as Mermaid").set_defaults(func=cmd_graph)

    ev = sub.add_parser("evaluate", help="run the evaluation harness")
    ev.add_argument("--json")
    ev.set_defaults(func=cmd_evaluate)

    sv = sub.add_parser("serve", help="run the FastAPI server")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
