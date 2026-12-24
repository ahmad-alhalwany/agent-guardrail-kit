"""Optional FastAPI screening service (`[server]` extra)."""

from retrieved_guardrail.server.app import create_app

__all__ = ["create_app"]
