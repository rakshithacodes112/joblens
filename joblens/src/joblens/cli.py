"""CLI entrypoints for running the JobLens server and seeding realistic datasets."""

from __future__ import annotations

import uvicorn


def run_server() -> None:
    uvicorn.run("joblens.api:app", host="127.0.0.1", port=8000, reload=False)


def seed_cli() -> None:
    from scripts.load_dataset import seed_database

    seed_database()


if __name__ == "__main__":
    run_server()
