"""Tests for toggling inflow/outflow boundary counting and occupancy UI on/off."""

import time

import numpy as np

from occupancy_tracker import OccupancyTracker, TrackState
from tests.test_web_security_and_rbac import _extract_csrf_token, _setup_and_login


def test_tracker_flow_counting_toggle_behavior(tmp_path):
    db_file = str(tmp_path / "flow.db")
    tracker = OccupancyTracker(
        db_path=db_file,
        enable_face_recognition=False,
        device="cpu",
        half_precision=False,
        flow_counting_enabled=False,
    )
    assert tracker.flow_counting_enabled is False

    # Draw overlay when OFF still draws minimal top bar (non-empty frame), and skips INFLOW/OUTFLOW lines
    frame = np.zeros((560, 1040, 3), dtype=np.uint8)
    out_off = tracker.draw_dashboard_overlay(frame, [], time.time())
    assert int(np.sum(out_off)) > 0

    # With flow_counting_enabled=False, crossing logic does not increment occupancy when toggled via setter
    tracker.set_flow_counting_enabled(True)
    assert tracker.flow_counting_enabled is True
    entry_y = tracker.entry_line[0][1]
    tr = TrackState(42, (200, entry_y - 20), timestamp=10.0)
    ev = tracker._evaluate_crossing(tr, (200, entry_y - 20), (200, entry_y + 25), curr_time=11.0)
    assert ev is not None and ev["event_type"] == "ENTRY"
    assert tracker.current_occupancy == 1


def test_api_flow_counting_toggle_and_ui_visibility(isolated_app, tmp_path, monkeypatch):
    settings_copy = tmp_path / "settings.yaml"
    settings_copy.write_text(
        "tracking:\n  flow_counting_enabled: false\n  entry_line_ratio: 0.42\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(isolated_app, "get_settings_path", lambda: str(settings_copy))
    monkeypatch.setitem(isolated_app.SETTINGS.setdefault("tracking", {}), "flow_counting_enabled", False)

    client = isolated_app.app.test_client()
    _setup_and_login(client)

    # Default state is OFF -> Entry Zone pill and Occupancy link have d-none
    rec_off = client.get("/recognition")
    assert rec_off.status_code == 200
    assert b'data-flow-toggle' in rec_off.data
    assert b'Entry Zone (42%)</span>' in rec_off.data
    assert b'class="hud-pill d-none" data-flow-ui><span class="text-success">' in rec_off.data
    csrf_tok = _extract_csrf_token(rec_off.data)

    # Toggle ON
    resp_on = client.post(
        "/api/settings/flow-counting",
        headers={"X-CSRFToken": csrf_tok},
        json={"enabled": True},
    )
    assert resp_on.status_code == 200
    assert resp_on.get_json()["flow_counting_enabled"] is True
    assert "flow_counting_enabled: true" in settings_copy.read_text(encoding="utf-8")

    rec_on = client.get("/recognition")
    assert b'class="hud-pill " data-flow-ui><span class="text-success">' in rec_on.data

    # Toggle back OFF
    resp_off = client.post(
        "/api/settings/flow-counting",
        headers={"X-CSRFToken": csrf_tok},
        json={"enabled": False},
    )
    assert resp_off.status_code == 200
    assert resp_off.get_json()["flow_counting_enabled"] is False
    assert "flow_counting_enabled: false" in settings_copy.read_text(encoding="utf-8")

    # Viewer cannot toggle flow counting (403)
    client.post(
        "/system-health/users/create",
        data={"csrf_token": csrf_tok, "username": "viewer_flow", "password": "ViewerPassword1", "role": "Viewer"},
    )
    client.get("/logout")
    with isolated_app.db.get_connection() as conn:
        conn.execute("UPDATE app_users SET must_change_password = 0 WHERE username = 'viewer_flow'")
    ltok = _extract_csrf_token(client.get("/login").data)
    client.post("/login", data={"csrf_token": ltok, "username": "viewer_flow", "password": "ViewerPassword1"})
    vtok = _extract_csrf_token(client.get("/dashboard").data)
    assert client.post("/api/settings/flow-counting", headers={"X-CSRFToken": vtok}, json={"enabled": True}).status_code == 403
