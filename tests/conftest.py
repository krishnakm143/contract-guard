import os
from pathlib import Path

import pytest

os.environ["LLM_OFFLINE"] = "1"  # tests never hit the network

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="session")
def contracts() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in (DATA / "contracts").glob("*.txt")}


@pytest.fixture(scope="session")
def reviewer():
    from contractguard.llm import LLMClient
    from contractguard.pipeline import ContractReviewer

    return ContractReviewer(llm=LLMClient(offline=True))
