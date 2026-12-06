"""Entry point for hosting (Render): gunicorn --chdir whyfake_app wsgi:app
Loads the transformer FIRST, while memory is still empty, so its short loading peak does not add to the rest of the app."""
import pipeline  # noqa: E402
pipeline.status()
from app import app  # noqa: E402,F401
