.PHONY: install test lint format run eval demo data docker clean

install:
	pip install -e ".[dev]"

test:
	LLM_OFFLINE=1 pytest -q

lint:
	ruff check src tests

format:
	ruff check --fix src tests

run:
	uvicorn contractguard.api:app --reload --port 8000

eval:
	LLM_OFFLINE=1 python -m contractguard.evaluate

demo:
	mkdir -p reports
	contractguard review data/contracts/saas_msa.txt --html reports/saas_msa.html --docx reports/saas_msa.docx
	contractguard review data/contracts/saas_msa.txt --as provider --html reports/saas_msa_provider.html

data:
	python -m contractguard.dataset

docker:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache build dist reports *.egg-info src/*.egg-info
