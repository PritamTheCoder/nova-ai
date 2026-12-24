# NOVA — common tasks. `make` lists them. First time: `make install`, then `make run`.

HOST ?= 127.0.0.1
PORT ?= 8765
# Which backend a session starts on: gemini (Gemini Live API), groq (Groq API + local Kokoro
# voice) or local (whisper + Qwen + Kokoro on this laptop). Failures still fall back.
MODE ?= gemini
NOVA_MODE := $(if $(filter local,$(MODE)),pipeline,$(if $(filter gemini,$(MODE)),realtime,$(MODE)))
URL := http://$(HOST):$(PORT)
PID_FILE := data/server.pid
LOG_FILE := data/server.log
VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)

.DEFAULT_GOAL := help
# Apple Silicon gets the fully offline mode (MLX); anything else gets the Kokoro voice for Groq.
APPLE_SILICON := $(and $(filter Darwin,$(shell uname -s)),$(filter arm64,$(shell uname -m)))
EXTRA := $(if $(APPLE_SILICON),local,voice)

.PHONY: help install models env docker-up docker-down run demo gemini groq local stop restart status logs open test lint format typecheck check probe smoke bench knowledge skill package version clean

help: ## List the available commands
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  \033[1m%-12s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## One-time setup: dependencies, .env from .env.example, and the local models
	@command -v uv > /dev/null || { echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
	uv sync --extra $(EXTRA)
	@$(MAKE) --no-print-directory env
	@$(MAKE) --no-print-directory models
	@echo ""
	@echo "Done. Put your own API keys in .env (GEMINI_API_KEY, optionally GROQ_API_KEY), then: make run"

env: ## Create .env from .env.example if it does not exist yet (never overwrites)
	@if [ -f .env ]; then echo ".env already exists: left unchanged"; \
	else cp .env.example .env && echo "Created .env from .env.example: add your API keys there"; fi

models: ## Download the local models into models/ (skips what is already there)
	uv run python -m scripts.download_models

docker-up: ## Build and start NOVA in Docker (Gemini + Groq modes) at http://localhost:8765
	@$(MAKE) --no-print-directory env
	docker compose up --build -d
	@echo "NOVA is starting at http://localhost:$(PORT) (logs: docker compose logs -f nova)"

docker-down: ## Stop the Docker container
	docker compose down

run: ## Run the server in the foreground (Ctrl+C to stop)
	@holder=$$(lsof -nP -tiTCP:$(PORT) -sTCP:LISTEN 2>/dev/null | head -1); \
	if [ -n "$$holder" ]; then \
		echo "Port $(PORT) is already in use by pid $$holder ($$(ps -o comm= -p $$holder))."; \
		if [ -f $(PID_FILE) ] && kill -0 $$(cat $(PID_FILE)) 2>/dev/null; then \
			echo "That is the background server from 'make demo': run 'make stop' first, or just open $(URL)"; \
		else echo "Stop that process, or run on another port: make run PORT=8766"; fi; \
		exit 1; \
	fi
	NOVA_PORT=$(PORT) NOVA_DEFAULT_MODE=$(NOVA_MODE) uv run python main.py

gemini: ## Start the demo on Gemini Live (API; falls back to Groq, then local)
	@$(MAKE) --no-print-directory demo MODE=gemini

groq: ## Start the demo on Groq (API hears and replies; the voice runs on this laptop)
	@$(MAKE) --no-print-directory demo MODE=groq

local: ## Start the demo on this laptop: whisper, Qwen and Kokoro (cloud only if it fails)
	@$(MAKE) --no-print-directory demo MODE=local

demo: ## Start the server in the background, wait until healthy, open the browser
	@mkdir -p data
	@if [ -f $(PID_FILE) ] && kill -0 $$(cat $(PID_FILE)) 2>/dev/null; then \
		echo "NOVA is already running (pid $$(cat $(PID_FILE))); run 'make stop' to change mode"; \
	else \
		NOVA_PORT=$(PORT) NOVA_DEFAULT_MODE=$(NOVA_MODE) nohup uv run python main.py > $(LOG_FILE) 2>&1 & echo $$! > $(PID_FILE); \
		echo "Starting NOVA in $(MODE) mode (pid $$(cat $(PID_FILE))), log: $(LOG_FILE)"; \
	fi
	@for i in $$(seq 1 60); do \
		curl -fs $(URL)/api/health > /dev/null && break; \
		if ! kill -0 $$(cat $(PID_FILE)) 2>/dev/null; then echo "NOVA exited; see $(LOG_FILE)"; tail -20 $(LOG_FILE); exit 1; fi; \
		sleep 0.5; \
	done
	@curl -fs $(URL)/api/health > /dev/null || { echo "NOVA did not become healthy; see $(LOG_FILE)"; exit 1; }
	@echo "NOVA is ready at $(URL)"
	@$(MAKE) --no-print-directory status
	@$(MAKE) --no-print-directory open

open: ## Open NOVA in Chrome, else Brave, else the default browser
	@if [ -d "/Applications/Google Chrome.app" ]; then open -a "Google Chrome" $(URL); \
	elif [ -d "/Applications/Brave Browser.app" ]; then open -a "Brave Browser" $(URL); \
	elif command -v xdg-open > /dev/null; then xdg-open $(URL); \
	elif command -v open > /dev/null; then open $(URL); \
	else echo "Open $(URL) in Chrome or Brave"; fi

stop: ## Stop the background server started by `make demo`
	@if [ -f $(PID_FILE) ] && kill -0 $$(cat $(PID_FILE)) 2>/dev/null; then \
		pid=$$(cat $(PID_FILE)); kill $$pid; \
		for i in $$(seq 1 40); do kill -0 $$pid 2>/dev/null || break; sleep 0.25; done; \
		if kill -0 $$pid 2>/dev/null; then echo "NOVA (pid $$pid) did not exit within 10 s"; exit 1; fi; \
		echo "Stopped NOVA (pid $$pid)"; \
	else echo "NOVA is not running"; fi
	@rm -f $(PID_FILE)

restart: stop demo ## Restart the background server

status: ## Show which capabilities the running server has
	@curl -fs $(URL)/api/health | python3 -m json.tool || echo "NOVA is not responding at $(URL)"

logs: ## Follow the background server log
	tail -f $(LOG_FILE)

test: ## Run the test suite
	uv run pytest -q

lint: ## Lint with ruff
	uv run ruff check .

format: ## Format the code with ruff
	uv run ruff format .

typecheck: ## Type-check with pyright
	uv run pyright

check: ## All quality gates: lint, format check, types, tests (and the private skill, if present)
	uv run ruff check .
	uv run ruff format --check .
	uv run pyright
	uv run pytest -q
	uv run python -m scripts.check_skill

package: ## Build the PyPI package into dist/ and check that its `nova` command runs
	uv build -q
	uvx --isolated --from dist/nova_avatar-$(VERSION)-py3-none-any.whl nova version

skill: ## Private: check the Agensi skill and build dist/nova-voice-assistant-<version>.zip to upload
	uv run python -m scripts.check_skill --build

version: ## Set the release version everywhere (pyproject, skill, install pins): make version V=1.0.0
	@test -n "$(V)" || { echo "usage: make version V=X.Y.Z"; exit 1; }
	uv run python -m scripts.check_skill --set-version $(V)
	uv lock

probe: ## Check every Gemini key with a real Live connection (never prints keys)
	uv run python -m scripts.probe

smoke: ## One spoken Live round trip; writes data/smoke.wav and prints latency
	uv run python -m scripts.live_smoke

bench: ## Benchmark local vision (Qwen) latency and memory
	uv run python -m scripts.benchmark vision --runs 5

knowledge: ## Rebuild chunks.json and sources.json from your own knowledge/presentation.pdf (not in the repo)
	uv run python -m scripts.build_knowledge

clean: ## Remove caches (keeps data/ and the conversation database)
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -not -path './.venv/*' -exec rm -rf {} +
