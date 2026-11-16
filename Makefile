.PHONY: install install-experiments lock lint format test \
        build-artifacts build-real build-synthetic data-real \
        api web diagnostics demo \
        docker-build docker-up docker-down clean

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

# Installs from the lockfiles, so a local build resolves exactly the versions
# the reported results were produced with. requirements-dev.lock already
# includes the experiments extra.
install:
	pip install -r requirements-dev.lock
	pip install --no-deps -e .
	cd web && npm ci

install-experiments:
	pip install -r requirements-dev.lock
	pip install --no-deps -e .

# Re-resolve the locks after changing dependencies in pyproject.toml.
lock:
	uv pip compile pyproject.toml --universal --python-version 3.12 -o requirements.lock
	uv pip compile pyproject.toml --extra dev --extra experiments --universal --python-version 3.12 -o requirements-dev.lock

# ---------------------------------------------------------------------------
# Quality gates — the same checks CI runs
# ---------------------------------------------------------------------------

lint:
	ruff check .
	black --check .
	cd web && npm run lint && npm run typecheck

format:
	ruff check --fix .
	black .

test:
	pytest --cov=gridguard --cov-report=term-missing

# ---------------------------------------------------------------------------
# Artifacts
#
# build-artifacts is the one canonical command: it verifies/downloads data,
# preprocesses, trains, calibrates uncertainty, evaluates, and writes a
# manifest recording exactly what was built. The deployed backend never trains
# — it loads what this produced.
# ---------------------------------------------------------------------------

build-artifacts:
	python scripts/build_artifacts.py

build-real:
	python scripts/build_artifacts.py --mode real

build-synthetic:
	python scripts/build_artifacts.py --mode synthetic

# Refresh the curated measured datasets from the OEDI data lake. Only needed to
# change the window or add a site — the curated parquet files are committed, so
# a fresh clone runs on real data with no download.
data-real:
	python scripts/download_data.py --refresh-curated

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

api:
	uvicorn gridguard.api.main:app --reload --host 0.0.0.0 --port 8000

web:
	cd web && npm run dev

# Offline research diagnostics: writes report figures and the CSVs behind them
# to artifacts/reports/diagnostics/. Needs `make install-experiments` first.
diagnostics:
	python experiments/run_diagnostics.py

demo:
	@echo "GridGuard — run these in separate terminals:"
	@echo ""
	@echo "  make build-artifacts   (once: builds models + calibration + manifest)"
	@echo "  make api               -> http://localhost:8000/docs"
	@echo "  make web               -> http://localhost:3000"
	@echo ""
	@echo "  Optional research diagnostics:"
	@echo "  make diagnostics       -> artifacts/reports/diagnostics/"

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------

# `docker compose up` is the whole demo: it builds artifacts once, then starts
# the API and the web app in dependency order.

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down -v



# ---------------------------------------------------------------------------
# Housekeeping
# ---------------------------------------------------------------------------

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache .coverage coverage.xml htmlcov .ruff_cache artifacts/
	@echo "Removed derived artifacts. data/curated/ is version-controlled and kept."
