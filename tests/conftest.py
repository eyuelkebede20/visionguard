"""Pytest fixtures providing isolated temporary SQLite database and Flask test client."""

import importlib
import os
import sys

import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@pytest.fixture()
def isolated_app(tmp_path, monkeypatch):
    """Load/reconfigure app with an isolated temporary SQLite database and face_database."""
    db_path = str(tmp_path / "test_system.db")
    monkeypatch.setenv("OCCUPANCY_DB_PATH", db_path)
    monkeypatch.setenv("EDGE_API_KEY", "test-edge-secret-key")
    monkeypatch.setenv("FORCE_HTTPS", "0")
    monkeypatch.setenv("SESSION_COOKIE_SECURE", "0")

    import app as web_app
    import database.db_manager as db_mod

    # Point DatabaseManager to temp DB and re-initialize schema + auth table
    web_app.db = db_mod.DatabaseManager(db_path=db_path)
    web_app.init_auth_users()
    web_app.backup_scheduler.stop()
    if hasattr(web_app.stream_manager, "lock_path"):
        monkeypatch.setattr(web_app.stream_manager, "lock_path", str(tmp_path / "cameras.lock"))
    web_app.app.config["TESTING"] = False
    web_app.app.config["WTF_CSRF_ENABLED"] = True
    web_app.limiter.reset()

    face_dir = str(tmp_path / "face_database")
    trainer_path = str(tmp_path / "models" / "face_trainer.yml")
    label_map_path = str(tmp_path / "models" / "label_map.json")
    os.makedirs(face_dir, exist_ok=True)
    os.makedirs(os.path.dirname(trainer_path), exist_ok=True)

    monkeypatch.setattr(web_app, "get_face_database_dir", lambda: face_dir)
    monkeypatch.setattr(web_app, "get_face_trainer_path", lambda: trainer_path)
    monkeypatch.setattr(web_app, "get_label_map_path", lambda: label_map_path)
    monkeypatch.setattr(
        web_app,
        "_safe_retrain_face_model",
        lambda: web_app.train_face_model(
            dataset_path=face_dir, trainer_path=trainer_path, label_map_path=label_map_path
        ),
    )

    importlib.invalidate_caches()
    return web_app
