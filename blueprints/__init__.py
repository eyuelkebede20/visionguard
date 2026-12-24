"""Modular Flask route registration package for VisionGuard AI."""


def bind_routes(app, routes, *, login_required, role_required, limiter=None, csrf=None):
    """
    Register declarative route specifications onto `app` while preserving legacy endpoint names.

    Each item in `routes` is `(rule, endpoint, view_func, opts)` where `opts` may contain:
      - `methods`: tuple/list of HTTP methods (default `("GET",)`)
      - `auth`: bool (default `True`; wraps with `login_required`)
      - `roles`: tuple of allowed role strings (wraps with `role_required(*roles)`)
      - `limit`: rate-limit string applied via `limiter.limit(...)`
      - `csrf_exempt`: bool (applies `csrf.exempt`)
      - `defaults`: dict passed to `app.add_url_rule`
    """
    wrapped_cache = {}
    for rule, endpoint, raw_handler, opts in routes:
        opts = opts or {}
        cache_key = (
            id(raw_handler),
            bool(opts.get("auth", True)),
            tuple(opts.get("roles") or ()),
            opts.get("limit"),
            bool(opts.get("csrf_exempt", False)),
        )
        view_func = wrapped_cache.get(cache_key)
        if view_func is None:
            view_func = raw_handler
            roles = opts.get("roles")
            if roles:
                view_func = role_required(*roles)(view_func)
            if opts.get("auth", True):
                view_func = login_required(view_func)
            limit_spec = opts.get("limit")
            if limit_spec and limiter is not None:
                limit_methods = opts.get("limit_methods")
                if limit_methods:
                    view_func = limiter.limit(limit_spec, methods=limit_methods)(view_func)
                else:
                    view_func = limiter.limit(limit_spec)(view_func)
            if opts.get("csrf_exempt") and csrf is not None:
                view_func = csrf.exempt(view_func)
            wrapped_cache[cache_key] = view_func

        add_kwargs = {"endpoint": endpoint, "view_func": view_func}
        if "methods" in opts:
            add_kwargs["methods"] = list(opts["methods"])
        if "defaults" in opts:
            add_kwargs["defaults"] = opts["defaults"]
        app.add_url_rule(rule, **add_kwargs)


def register_blueprints(app, csrf, limiter, login_required, role_required, role_admin, role_security):
    """Register all domain route modules onto the Flask application."""
    from blueprints.alerts import register_alerts_routes
    from blueprints.auth import register_auth_routes
    from blueprints.cameras import register_cameras_routes
    from blueprints.employees import register_employees_routes
    from blueprints.system import register_system_routes
    from blueprints.tracks import register_tracks_routes

    register_auth_routes(app, limiter, login_required, role_required)
    register_employees_routes(app, login_required, role_required, role_admin)
    register_cameras_routes(app, limiter, login_required, role_required, role_admin, role_security)
    register_alerts_routes(app, login_required, role_required, role_admin, role_security)
    register_system_routes(app, csrf, limiter, login_required, role_required, role_admin, role_security)
    register_tracks_routes(app, login_required, role_required, role_admin, role_security)
