#!/usr/bin/env bash
cd "$(dirname "$0")"
exec .venv/bin/python -m uvicorn backend.main:app --port 8000
