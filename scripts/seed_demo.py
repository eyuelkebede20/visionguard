"""
Demo Seeding Utility — VisionGuard AI
=====================================
Provisions initial RBAC accounts with freshly generated random passwords printed
once to stdout (zero hardcoded credentials). It does not read or require the
biometric face database; enroll faces through the UI/CLI after seeding.

Usage:
    python scripts/seed_demo.py
"""

import os
import secrets
import sys

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from werkzeug.security import generate_password_hash  # noqa: E402

from app import ROLE_ADMIN, ROLE_SECURITY, ROLE_VIEWER, db, init_auth_users  # noqa: E402


def _random_strong_password():
    return "Vg!" + secrets.token_urlsafe(10) + "9A"


def seed():
    init_auth_users()

    # Seed RBAC users only if app_users is currently empty. No biometric data is created.
    with db.get_connection() as conn:
        count = conn.execute("SELECT COUNT(*) FROM app_users").fetchone()[0]
        if count == 0:
            generated = []
            for uname, role in (
                ("sysadmin", ROLE_ADMIN),
                ("sec_officer", ROLE_SECURITY),
                ("viewer_user", ROLE_VIEWER),
            ):
                pw = _random_strong_password()
                conn.execute(
                    """
                    INSERT INTO app_users (username, password_hash, role, must_change_password, is_active)
                    VALUES (?, ?, ?, 1, 1)
                    """,
                    (uname, generate_password_hash(pw), role),
                )
                generated.append((uname, role, pw))
            print("[SEED] Created initial RBAC accounts (change required on first login):")
            for uname, role, pw in generated:
                print(f"  - {role:16s} | username={uname} | temp_password={pw}")
        else:
            print(f"[SEED] app_users already has {count} account(s); skipping user seeding.")


if __name__ == "__main__":
    seed()
