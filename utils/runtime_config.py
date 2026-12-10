"""Shared environment loading and port resolution helpers."""

import os


def load_env(project_root=None):
    """Load variables from .env in project_root without overriding existing OS env vars."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False

    root = project_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_path = os.path.join(root, ".env")
    if os.path.isfile(env_path):
        return bool(load_dotenv(env_path, override=False))
    return False


def get_port(default=5000):
    """Resolve listening port consistently across wsgi.py and app.py."""
    raw = (os.environ.get("PORT") or os.environ.get("FLASK_PORT") or str(default)).strip()
    try:
        return int(raw)
    except ValueError:
        return int(default)
