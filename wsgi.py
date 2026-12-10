"""
Production WSGI Entrypoint
==========================
Serves the hardened Flask application using Waitress (on Windows/Linux)
and starts the always-on MultiCameraManager background pipelines at boot.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.runtime_config import get_port, load_env  # noqa: E402

load_env(PROJECT_ROOT)

from app import CLOUD_DASHBOARD_ONLY, SETTINGS, stream_manager  # noqa: E402
from app import app as application
from camera_engine.manager import MultiCameraManager  # noqa: E402


def main():
    host = os.environ.get("FLASK_HOST", "0.0.0.0")
    port = get_port(5000)
    default_threads = int(SETTINGS.get("runtime", {}).get("waitress_threads", 24))
    threads = int(os.environ.get("WAITRESS_THREADS") or os.environ.get("WSGI_THREADS") or default_threads)

    if isinstance(stream_manager, MultiCameraManager) and not CLOUD_DASHBOARD_ONLY:
        stream_manager.start()

    try:
        try:
            from waitress import serve

            print(f"Serving VisionGuard AI (Waitress WSGI) on http://{host}:{port} (threads={threads})")
            serve(application, host=host, port=port, threads=threads)
        except ImportError:
            print(f"Waitress not installed; falling back to Flask threaded server on http://{host}:{port}")
            application.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
    finally:
        if hasattr(stream_manager, "shutdown"):
            stream_manager.shutdown()


if __name__ == "__main__":
    main()
