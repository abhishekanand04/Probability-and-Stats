"""Vertex AI custom container entrypoint. Same contract as src.serve."""

from src.serve import app, load_artifacts

load_artifacts()
