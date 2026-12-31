"""WSGI application entry point for production-capable local serving."""

from app import app as application

__all__ = ["application"]
