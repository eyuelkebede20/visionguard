"""
Legacy attendance table initializer wrapper.

Superseded by DatabaseManager.init_db(); kept as a safe CLI wrapper so running
this script directly initializes the complete, up-to-date schema instead of an
outdated partial table definition.
"""

import os
import sys

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = APP_DIR
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from database.db_manager import DatabaseManager


def main(db_path=None):
    """Initialize the full database schema via DatabaseManager."""
    db = DatabaseManager(db_path=db_path)
    db.init_db()
    print("Database Schema Ready (via DatabaseManager.init_db)")
    return db


if __name__ == "__main__":
    main()
