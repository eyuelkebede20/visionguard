"""Modular Flask route registration package for VisionGuard AI."""


def register_blueprints(app, csrf, limiter, login_required, role_required, role_admin, role_security):
    """Register all domain route modules onto the Flask application."""
    from blueprints.alerts import register_alerts_routes
    from blueprints.auth import register_auth_routes
    from blueprints.cameras import register_cameras_routes
    from blueprints.employees import register_employees_routes
    from blueprints.system import register_system_routes

    register_auth_routes(app, limiter, login_required)
    register_employees_routes(app, login_required, role_required, role_admin)
    register_cameras_routes(app, limiter, login_required, role_required, role_admin, role_security)
    register_alerts_routes(app, login_required, role_required, role_admin, role_security)
    register_system_routes(app, csrf, limiter, login_required, role_required, role_admin, role_security)
