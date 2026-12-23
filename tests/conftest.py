from pathlib import Path

# Ensure `app` package imports resolve when running pytest from backend/
ROOT = Path(__file__).resolve().parents[1]
