.PHONY: install run seed test lint bench eval ext docker-up docker-down

install:
	pip install --no-build-isolation -e ".[dev]"

run:
	uvicorn joblens.api:app --host 127.0.0.1 --port 8000 --reload

seed:
	python scripts/load_dataset.py --count 120 --reset

test:
	pytest -v

lint:
	ruff check src tests scripts benchmarks

bench:
	python benchmarks/run_benchmarks.py --scales 10000 50000 100000

eval:
	python benchmarks/eval_harness.py

ext:
	cd extension && npm install && npm run typecheck && npm run build

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down -v
