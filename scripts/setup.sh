#!/bin/bash
# One-time setup on macOS (Apple Silicon or Intel) or Linux with Google Chrome installed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
command -v uv >/dev/null || { echo "Install uv first: brew install uv   (or see https://docs.astral.sh/uv/)"; exit 1; }
uv python install 3.12
uv sync
# macOS can flag .pth files as hidden (e.g. iCloud Desktop), which newer Pythons skip. The ./jb launcher does not
# depend on them, but clear the flag anyway so `uv run` also works.
if command -v chflags >/dev/null; then chflags nohidden .venv/lib/python3.12/site-packages/*.pth 2>/dev/null || true; fi
[ -f .env ] || cp .env.example .env
chmod +x jb
echo
chmod 600 .env
echo "Setup complete. Next:"
echo "  1. Fill .env: TYPESAFE_API_KEY (Jev), HF_TOKEN (accept Online-Mind2Web terms on Hugging Face), OPENAI_API_KEY (judge)"
echo "  2. Text helper: brew install ollama && ollama pull gemma3:4b"
echo "  3. ./jb doctor"
echo "  4. ./jb mind2web download --split test_task      # ~1.5 GB"
echo "  5. Free plumbing test: ./jb mind2web eval --backend mock --tasks 3 --techniques baseline --out results/mock-m2w"
