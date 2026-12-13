"""Authentication, setup, and password management routes."""

from datetime import datetime, timedelta

from flask import Response, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash


def favicon():
    """Serve an inline SVG shield icon so browsers never log 404 on /favicon.ico."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="14" fill="#1d4ed8"/>'
        '<path d="M32 12l16 6v14c0 10.5-6.8 19.8-16 22-9.2-2.2-16-11.5-16-22V18l16-6z" '
        'fill="none" stroke="#ffffff" stroke-width="4"/></svg>'
    )
    return Response(svg, mimetype="image/svg+xml")


def index():
    import app as m

    if not m._has_any_users():
        return redirect(url_for("setup"))
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


def setup():
    """One-time initial Administrator provisioning when no users exist."""
    import app as m

    if m._has_any_users():
        flash("System setup is already completed. Please sign in.", "info")
        return redirect(url_for("login"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if len(username) < 3:
            flash("Administrator username must be at least 3 characters.", "danger")
            return render_template("setup.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("setup.html")

        strong_ok, msg = m._validate_password_strength(password)
        if not strong_ok:
            flash(msg, "danger")
            return render_template("setup.html")

        with m.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO app_users (username, password_hash, role, must_change_password, password_updated_at)
                VALUES (?, ?, ?, 0, ?)
                """,
                (
                    username,
                    generate_password_hash(password),
                    m.ROLE_ADMIN,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )

        m._audit(
            "INITIAL_SETUP",
            target=username,
            details="Provisioned initial Administrator account",
            username=username,
            role=m.ROLE_ADMIN,
        )
        flash("Administrator account created. You may now sign in.", "success")
        return redirect(url_for("login"))

    return render_template("setup.html")


def login():
    import app as m

    if not m._has_any_users():
        return redirect(url_for("setup"))

    if "user_id" in session:
        if session.get("must_change_password"):
            return redirect(url_for("change_password"))
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        remember_me = request.form.get("remember_me") in ("1", "true", "on", "yes")

        with m.db.get_connection() as conn:
            user = conn.execute(
                "SELECT * FROM app_users WHERE LOWER(username) = LOWER(?)",
                (username,),
            ).fetchone()

        if user and user["is_active"] is not None and int(user["is_active"]) == 0:
            m._audit("LOGIN_DISABLED", target=username, details="Account deactivated", status="DENIED")
            flash("This account has been deactivated. Contact an Administrator.", "danger")
            return render_template("login.html"), 403

        if user and user["locked_until"]:
            try:
                locked_dt = datetime.strptime(str(user["locked_until"]), "%Y-%m-%d %H:%M:%S")
                if datetime.now() < locked_dt:
                    mins_left = max(1, int((locked_dt - datetime.now()).total_seconds() // 60) + 1)
                    m._audit(
                        "LOGIN_LOCKED",
                        target=user["username"],
                        details=f"Locked until {user['locked_until']}",
                        status="DENIED",
                    )
                    flash(
                        f"Account temporarily locked after repeated failures. Try again in {mins_left} minute(s).",
                        "danger",
                    )
                    return render_template("login.html"), 429
            except Exception as exc:
                m.app.logger.debug("Invalid locked_until format for user %s: %s", username, exc)

        if user and check_password_hash(user["password_hash"], password):
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with m.db.get_connection() as conn:
                conn.execute(
                    "UPDATE app_users SET last_login = ?, failed_attempts = 0, locked_until = NULL WHERE id = ?",
                    (now_str, user["id"]),
                )

            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["role"] = user["role"]
            session["sv"] = int(user["session_version"] if user["session_version"] is not None else 1)
            session["must_change_password"] = bool(user["must_change_password"])
            session.permanent = remember_me

            m._audit(
                "LOGIN_SUCCESS",
                target=user["username"],
                details=f"Role={user['role']}, remember_me={remember_me}",
                username=user["username"],
                role=user["role"],
            )

            if session["must_change_password"]:
                flash("Password update required before accessing the console.", "warning")
                return redirect(url_for("change_password"))

            next_url = request.args.get("next") or request.form.get("next")
            if m._is_safe_redirect(next_url):
                return redirect(next_url)
            return redirect(url_for("dashboard"))

        if user:
            attempts = int(user["failed_attempts"] or 0) + 1
            locked_until = None
            if attempts >= 5:
                locked_until = (datetime.now() + timedelta(minutes=10)).strftime("%Y-%m-%d %H:%M:%S")
                m._audit(
                    "ACCOUNT_LOCKED",
                    target=user["username"],
                    details=f"Locked for 10m after {attempts} failed attempts",
                    status="DENIED",
                )
            with m.db.get_connection() as conn:
                conn.execute(
                    "UPDATE app_users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                    (attempts, locked_until, user["id"]),
                )

        m._audit(
            "LOGIN_FAILED",
            target=username or "unknown",
            details="Invalid credentials submitted",
            status="FAILED",
            username=username or "anonymous",
            role="Unauthenticated",
        )
        flash("Invalid username or password.", "danger")

    return render_template("login.html")


def change_password():
    """Enforce first-login or voluntary password updates with complexity validation."""
    import app as m

    if request.method == "POST":
        current_pw = request.form.get("current_password", "")
        new_pw = request.form.get("new_password", "")
        confirm_pw = request.form.get("confirm_password", "")

        with m.db.get_connection() as conn:
            user = conn.execute(
                "SELECT * FROM app_users WHERE id = ?",
                (session["user_id"],),
            ).fetchone()

        if not user or not check_password_hash(user["password_hash"], current_pw):
            m._audit("PASSWORD_CHANGE_FAILED", target=session.get("username", ""), status="FAILED")
            flash("Current password is incorrect.", "danger")
            return render_template("change_password.html", forced=bool(session.get("must_change_password")))

        if new_pw != confirm_pw:
            flash("New password and confirmation do not match.", "danger")
            return render_template("change_password.html", forced=bool(session.get("must_change_password")))

        if current_pw == new_pw:
            flash("New password must be different from your current password.", "danger")
            return render_template("change_password.html", forced=bool(session.get("must_change_password")))

        strong_ok, msg = m._validate_password_strength(new_pw)
        if not strong_ok:
            flash(msg, "danger")
            return render_template("change_password.html", forced=bool(session.get("must_change_password")))

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new_session_version = int(user["session_version"] or 1) + 1
        with m.db.get_connection() as conn:
            conn.execute(
                """
                UPDATE app_users
                SET password_hash = ?, must_change_password = 0, password_updated_at = ?,
                    session_version = ?
                WHERE id = ?
                """,
                (generate_password_hash(new_pw), now_str, new_session_version, user["id"]),
            )

        session["must_change_password"] = False
        session["sv"] = new_session_version
        m._audit("PASSWORD_CHANGED", target=user["username"], details="Password updated successfully")
        flash("Your password has been updated.", "success")
        return redirect(url_for("dashboard"))

    return render_template("change_password.html", forced=bool(session.get("must_change_password")))


def logout():
    import app as m

    if "username" in session:
        m._audit("LOGOUT", target=session.get("username", ""))
    session.clear()
    flash("You have been signed out.", "info")
    return redirect(url_for("login"))


from blueprints import bind_routes


def register_auth_routes(app, limiter, login_required, role_required):
    """Register authentication routes directly with legacy endpoint names."""
    routes = [
        ("/favicon.ico", "favicon", favicon, {"auth": False}),
        ("/", "index", index, {"auth": False}),
        ("/setup", "setup", setup, {"auth": False, "methods": ("GET", "POST")}),
        (
            "/login",
            "login",
            login,
            {"auth": False, "methods": ("GET", "POST"), "limit": "5 per minute; 30 per hour", "limit_methods": ["POST"]},
        ),
        ("/change-password", "change_password", change_password, {"methods": ("GET", "POST")}),
        ("/logout", "logout", logout, {"auth": False}),
    ]
    bind_routes(app, routes, login_required=login_required, role_required=role_required, limiter=limiter)
