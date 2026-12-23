#!/bin/bash
# Azure App Service startup for FastAPI (ASGI).
set -e
gunicorn -w 2 -k uvicorn.workers.UvicornWorker app.main:app --timeout 600 --bind=0.0.0.0:${PORT:-8000}
