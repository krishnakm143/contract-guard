"""FastAPI service.

POST /review          JSON report for contract text
POST /review/html     HTML report
POST /review/docx     Word document with redlines as tracked changes + comments
GET  /playbook        active playbook (rules, required clauses)
GET  /graph           LangGraph pipeline as Mermaid source
GET  /health          liveness + mode
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from . import __version__
from .docx_export import DOCX_MEDIA_TYPE, render_docx
from .pipeline import ContractReviewer, EmptyContractError
from .report import render_html
from .schemas import ReviewReport

MAX_CHARS = 200_000

app = FastAPI(
    title="ContractGuard",
    version=__version__,
    description="AI contract review: clause extraction, risk scoring against a playbook, and redline suggestions.",
)


class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=20, description="Plain-text contract")
    document_name: str = Field("contract", max_length=200)
    perspective: Literal["customer", "provider"] = Field(
        "customer", description="Side you review for: customer (recipient / employee) or provider (discloser / employer)"
    )


@lru_cache(maxsize=1)
def get_reviewer() -> ContractReviewer:
    return ContractReviewer()


def _review(req: ReviewRequest) -> ReviewReport:
    if len(req.text) > MAX_CHARS:
        raise HTTPException(status_code=413, detail=f"contract exceeds {MAX_CHARS} characters")
    try:
        return get_reviewer().review(req.text, document_name=req.document_name, perspective=req.perspective)
    except EmptyContractError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict:
    r = get_reviewer()
    return {"status": "ok", "version": __version__, "llm_mode": r.llm.mode, "playbook": r.playbook.name}


@app.post("/review", response_model=ReviewReport)
def review(req: ReviewRequest) -> ReviewReport:
    return _review(req)


@app.post("/review/html", response_class=HTMLResponse)
def review_html(req: ReviewRequest) -> str:
    return render_html(_review(req))


@app.post("/review/docx", response_class=Response)
def review_docx(req: ReviewRequest) -> Response:
    report = _review(req)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", req.document_name.rsplit(".", 1)[0]).strip("._") or "contract"
    return Response(
        content=render_docx(report), media_type=DOCX_MEDIA_TYPE,
        headers={"Content-Disposition": f'attachment; filename="{stem[:80]}-redline.docx"'},
    )


@app.get("/playbook")
def playbook() -> dict:
    return get_reviewer().playbook.model_dump()


@app.get("/graph", response_class=PlainTextResponse)
def graph() -> str:
    return get_reviewer().graph.get_graph().draw_mermaid()
