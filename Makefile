.PHONY: help install install-train test lint fmt smoke hygiene check clean

PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

help: ## Lista los targets disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Crea el entorno e instala dependencias de desarrollo (sin GPU)
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

install-train: ## Instala también las dependencias de entrenamiento (torch, etc.)
	$(BIN)/pip install -e ".[dev,train]"

test: ## Ejecuta la suite de tests
	$(BIN)/pytest

lint: ## Ruff check + format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

fmt: ## Formatea el código
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

smoke: ## Pipeline local completo con 8 muestras sintéticas
	$(BIN)/mednexo-ml smoke --out /tmp/mednexo-ml-smoke

hygiene: ## Falla si hay datos, pesos o binarios versionados
	$(PY) scripts/check_no_artifacts.py

check: lint test smoke hygiene ## Lo mismo que corre el CI
	@echo "check OK"

clean: ## Borra caches y artefactos locales
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage dist build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
