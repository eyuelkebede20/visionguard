"""
Local Edge AI -> Cloud Dashboard Sync Client (VisionGuard AI)
=============================================================
Runs alongside local main.py / YOLOv8 camera processing and pushes incremental
employees, attendance, occupancy events (with idempotency cursor), daily summary,
security alerts, and snapshot images to the cloud-hosted Flask dashboard
(/api/edge/sync and /api/edge/snapshot) over HTTPS.

Usage:
    python edge_sync.py --once
    python edge_sync.py --interval 15
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from utils.runtime_config import load_env  # noqa: E402

load_env(APP_DIR)

from database.db_manager import DatabaseManager  # noqa: E402

DEFAULT_CURSOR_PATH = os.path.join(APP_DIR, "config", ".edge_sync_cursor.json")


def load_cursor(cursor_path=DEFAULT_CURSOR_PATH):
    """Load last synced event/alert IDs from disk."""
    if os.path.exists(cursor_path):
        try:
            with open(cursor_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return {
                    "last_event_id": int(data.get("last_event_id", 0)),
                    "last_alert_id": int(data.get("last_alert_id", 0)),
                    "uploaded_snapshots": set(data.get("uploaded_snapshots", [])),
                }
        except Exception:
            pass
    return {"last_event_id": 0, "last_alert_id": 0, "uploaded_snapshots": set()}


def save_cursor(cursor_state, cursor_path=DEFAULT_CURSOR_PATH):
    """Persist cursor state safely to disk."""
    os.makedirs(os.path.dirname(cursor_path), exist_ok=True)
    serializable = {
        "last_event_id": int(cursor_state.get("last_event_id", 0)),
        "last_alert_id": int(cursor_state.get("last_alert_id", 0)),
        "uploaded_snapshots": sorted(list(cursor_state.get("uploaded_snapshots", [])))[-500:],
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(cursor_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


def build_sync_payload(
    db,
    date_str=None,
    event_limit=100,
    alert_limit=50,
    site_id=None,
    last_event_id=0,
    last_alert_id=0,
):
    """Collect employees, incremental occupancy events, alerts, attendance, and summary."""
    target_date = date_str or datetime.now().strftime("%Y-%m-%d")
    resolved_site = (site_id or os.environ.get("EDGE_SITE_ID") or "edge-default").strip()
    summary = db.get_daily_summary(date_str=target_date)
    if isinstance(summary, dict):
        summary = dict(summary)
        summary["site_id"] = resolved_site
    employees = db.get_all_employees(include_inactive=True)

    with db.get_connection() as conn:
        event_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM occupancy_events WHERE id > ? ORDER BY id ASC LIMIT ?",
                (int(last_event_id), int(event_limit)),
            ).fetchall()
        ]
        alert_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM security_alerts WHERE id > ? ORDER BY id ASC LIMIT ?",
                (int(last_alert_id), int(alert_limit)),
            ).fetchall()
        ]
        att_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT employee_id, date, time, camera_id FROM attendance WHERE date = ? ORDER BY id ASC",
                (target_date,),
            ).fetchall()
        ]

    for ev in event_rows:
        ev["edge_row_id"] = ev["id"]
    for al in alert_rows:
        al["edge_row_id"] = al["id"]

    return {
        "site_id": resolved_site,
        "employees": [
            {
                "employee_id": e["employee_id"],
                "name": e["name"],
                "department": e.get("department", ""),
                "position": e.get("position", ""),
                "is_active": e.get("is_active", 1) if e.get("is_active") is not None else 1,
            }
            for e in employees
        ],
        "daily_summary": summary,
        "attendance": att_rows,
        "occupancy_events": event_rows,
        "security_alerts": alert_rows,
    }


def upload_snapshot_file(cloud_url, api_key, snapshot_path, timeout=15):
    """Upload a local snapshot image to <cloud_url>/api/edge/snapshot via multipart/form-data."""
    if not snapshot_path:
        return False
    abs_path = snapshot_path if os.path.isabs(snapshot_path) else os.path.join(APP_DIR, snapshot_path)
    if not os.path.isfile(abs_path):
        return False

    boundary = uuid.uuid4().hex
    filename = os.path.basename(abs_path)
    with open(abs_path, "rb") as f:
        img_bytes = f.read()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="snapshot"; filename="{filename}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode("utf-8") + img_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    endpoint = cloud_url.rstrip("/") + "/api/edge/snapshot"
    req = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "X-Edge-Api-Key": api_key,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return bool(data.get("ok"))


def push_sync_payload(cloud_url, api_key, payload, timeout=15):
    """POST JSON payload to <cloud_url>/api/edge/sync using stdlib urllib."""
    endpoint = cloud_url.rstrip("/") + "/api/edge/sync"
    body = json.dumps(payload, default=str).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Edge-Api-Key": api_key,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sync_once(db, cloud_url, api_key, site_id=None, cursor_path=DEFAULT_CURSOR_PATH, upload_snapshots=True):
    """Run one incremental idempotent sync cycle and advance the local cursor on success."""
    cursor = load_cursor(cursor_path)
    payload = build_sync_payload(
        db,
        site_id=site_id,
        last_event_id=cursor["last_event_id"],
        last_alert_id=cursor["last_alert_id"],
    )

    if upload_snapshots:
        for al in payload.get("security_alerts", []):
            snap = al.get("snapshot_path")
            if snap and snap not in cursor["uploaded_snapshots"]:
                try:
                    if upload_snapshot_file(cloud_url, api_key, snap):
                        cursor["uploaded_snapshots"].add(snap)
                except Exception:
                    pass

    resp = push_sync_payload(cloud_url, api_key, payload)
    if not resp.get("ok", False):
        # Do not advance the cursor for a rejected batch; retry on the next cycle.
        raise RuntimeError(f"Cloud rejected sync batch: {resp}")
    if payload["occupancy_events"]:
        cursor["last_event_id"] = max(ev["id"] for ev in payload["occupancy_events"])
    if payload["security_alerts"]:
        cursor["last_alert_id"] = max(al["id"] for al in payload["security_alerts"])
    save_cursor(cursor, cursor_path)
    return resp


def main():
    parser = argparse.ArgumentParser(description="Sync local VisionGuard AI events to cloud dashboard.")
    parser.add_argument("--cloud-url", default=os.environ.get("CLOUD_APP_URL", ""), help="Cloud base URL")
    parser.add_argument("--api-key", default=os.environ.get("EDGE_API_KEY", ""), help="Shared EDGE_API_KEY")
    parser.add_argument("--site-id", default=os.environ.get("EDGE_SITE_ID", "edge-default"), help="Unique edge site ID")
    parser.add_argument("--interval", type=int, default=15, help="Polling interval in seconds")
    parser.add_argument("--once", action="store_true", help="Run a single sync cycle and exit")
    args = parser.parse_args()

    if not args.cloud_url or not args.api_key:
        print("Error: --cloud-url (or CLOUD_APP_URL) and --api-key (or EDGE_API_KEY) are required.")
        sys.exit(1)

    db = DatabaseManager()
    print(f"Edge Sync initialized (site={args.site_id}, source={db.backend_name}, target={args.cloud_url})")

    while True:
        try:
            resp = sync_once(db, args.cloud_url, args.api_key, site_id=args.site_id)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Synced -> {resp.get('synced')}")
        except urllib.error.HTTPError as exc:
            print(f"[ERROR] HTTP {exc.code}: {exc.read().decode('utf-8', errors='ignore')}")
        except Exception as exc:
            print(f"[ERROR] Sync failed: {exc}")

        if args.once:
            break
        time.sleep(max(3, args.interval))


if __name__ == "__main__":
    main()
