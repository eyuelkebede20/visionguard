"""
Security Alerts & Unknown Visitor Monitoring GUI [LEGACY / DEPRECATED]
======================================================================
Legacy Tkinter desktop viewer superseded by the Flask web console (/security-alerts).
Retained for backwards compatibility with main.py; queries DatabaseManager directly.
"""

import csv
import os
import sys
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from database.db_manager import DatabaseManager


class SecurityAlertsWindow:
    """Tkinter window for managing security alerts and pending unknown-visitor snapshots."""

    def __init__(self, parent=None, db_path=None):
        self.db = DatabaseManager(db_path=db_path)

        self.root = tk.Toplevel(parent) if parent else tk.Tk()
        self.root.title("Security Alerts & Unknown Visitor Monitoring")
        self.root.geometry("1160x700")
        self.root.minsize(900, 540)
        self.root.configure(bg="#F1F5F9")

        self.alerts = []
        self.snapshots = []
        self._build_ui()
        self.refresh_data()

    def _build_ui(self):
        # 1. Header
        header = tk.Frame(self.root, bg="#7F1D1D", pady=12)
        header.pack(fill="x")
        tk.Label(
            header,
            text="Institutional Security Alerts & Pending Snapshots",
            font=("Arial", 16, "bold"),
            fg="#FEF2F2",
            bg="#7F1D1D",
        ).pack()

        # 2. KPI Cards
        kpi_frame = tk.Frame(self.root, bg="#F1F5F9", pady=10)
        kpi_frame.pack(fill="x", padx=15)

        self.cards = {}
        card_defs = [
            ("active", "ACTIVE ALERTS", "#991B1B"),
            ("acknowledged", "ACKNOWLEDGED", "#0F766E"),
            ("dismissed", "DISMISSED", "#475569"),
            ("pending_snaps", "PENDING SNAPSHOTS", "#B45309"),
        ]
        for idx, (key, title, bg) in enumerate(card_defs):
            card = tk.Frame(kpi_frame, bg=bg, padx=12, pady=8, relief="ridge", bd=2)
            card.grid(row=0, column=idx, padx=5, sticky="nsew")
            kpi_frame.columnconfigure(idx, weight=1)
            tk.Label(card, text=title, font=("Arial", 8, "bold"), fg="#E2E8F0", bg=bg).pack()
            lbl = tk.Label(card, text="0", font=("Arial", 18, "bold"), fg="#FFFFFF", bg=bg)
            lbl.pack()
            self.cards[key] = lbl

        # 3. Filter & Workflow Bar
        ctrl = tk.Frame(self.root, bg="#FFFFFF", pady=8, padx=10, relief="solid", bd=1)
        ctrl.pack(fill="x", padx=15, pady=(0, 8))

        tk.Label(ctrl, text="Status:", bg="#FFFFFF").pack(side="left", padx=4)
        self.status_var = tk.StringVar(value="ALL")
        cb_st = ttk.Combobox(ctrl, textvariable=self.status_var, values=["ALL", "ACTIVE", "ACKNOWLEDGED", "DISMISSED"], width=14, state="readonly")
        cb_st.pack(side="left", padx=4)
        cb_st.bind("<<ComboboxSelected>>", lambda e: self.refresh_data())

        tk.Label(ctrl, text="Type:", bg="#FFFFFF").pack(side="left", padx=6)
        self.type_var = tk.StringVar(value="ALL")
        cb_tp = ttk.Combobox(ctrl, textvariable=self.type_var, values=["ALL", "UNKNOWN_PERSON", "CAPACITY_WARNING"], width=18, state="readonly")
        cb_tp.pack(side="left", padx=4)
        cb_tp.bind("<<ComboboxSelected>>", lambda e: self.refresh_data())

        tk.Label(ctrl, text="Search:", bg="#FFFFFF").pack(side="left", padx=6)
        self.search_var = tk.StringVar()
        se = tk.Entry(ctrl, textvariable=self.search_var, width=16)
        se.pack(side="left", padx=4)
        se.bind("<KeyRelease>", lambda e: self.refresh_data())

        tk.Button(ctrl, text="Refresh", command=self.refresh_data, bg="#2563EB", fg="white", font=("Arial", 9, "bold"), padx=10).pack(side="right", padx=4)
        tk.Button(ctrl, text="Export CSV", command=self.export_csv_dialog, bg="#059669", fg="white", font=("Arial", 9, "bold"), padx=10).pack(side="right", padx=4)
        tk.Button(ctrl, text="Dismiss Selected", command=self.dismiss_selected, bg="#64748B", fg="white", font=("Arial", 9, "bold"), padx=10).pack(side="right", padx=4)
        tk.Button(ctrl, text="Acknowledge Selected", command=self.acknowledge_selected, bg="#0D9488", fg="white", font=("Arial", 9, "bold"), padx=10).pack(side="right", padx=4)

        # 4. Notebook: Alerts + Pending Snapshots
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=15, pady=(0, 12))

        alerts_tab = tk.Frame(nb, bg="#FFFFFF")
        snaps_tab = tk.Frame(nb, bg="#FFFFFF")
        nb.add(alerts_tab, text="Security Alerts")
        nb.add(snaps_tab, text="Pending Visitor Snapshots")

        cols = ("ID", "Date", "Time", "Type", "Severity", "TrackID", "Message", "Status", "AcknowledgedBy")
        self.tree = ttk.Treeview(alerts_tab, columns=cols, show="headings", selectmode="browse")
        widths = {"ID": 55, "Date": 90, "Time": 80, "Type": 140, "Severity": 85, "TrackID": 70, "Message": 310, "Status": 115, "AcknowledgedBy": 130}
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=widths[c], anchor="center")

        self.tree.tag_configure("ACTIVE", background="#FEE2E2", foreground="#991B1B")
        self.tree.tag_configure("ACKNOWLEDGED", background="#CCFBF1", foreground="#115E59")
        self.tree.tag_configure("DISMISSED", background="#E2E8F0", foreground="#475569")

        sb1 = ttk.Scrollbar(alerts_tab, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb1.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb1.pack(side="right", fill="y")

        snap_cols = ("ID", "TrackID", "Date", "Time", "Status", "SnapshotPath")
        self.snap_tree = ttk.Treeview(snaps_tab, columns=snap_cols, show="headings", selectmode="browse")
        snap_widths = {"ID": 60, "TrackID": 85, "Date": 100, "Time": 90, "Status": 105, "SnapshotPath": 580}
        for c in snap_cols:
            self.snap_tree.heading(c, text=c)
            self.snap_tree.column(c, width=snap_widths[c], anchor="center")

        sb2 = ttk.Scrollbar(snaps_tab, orient="vertical", command=self.snap_tree.yview)
        self.snap_tree.configure(yscrollcommand=sb2.set)
        self.snap_tree.pack(side="left", fill="both", expand=True)
        sb2.pack(side="right", fill="y")

    def refresh_data(self):
        """Reload alerts, pending snapshots, and KPI counts."""
        all_alerts = self.db.get_security_alerts(limit=500)
        self.cards["active"].config(text=str(sum(1 for a in all_alerts if a["status"] == "ACTIVE")))
        self.cards["acknowledged"].config(text=str(sum(1 for a in all_alerts if a["status"] == "ACKNOWLEDGED")))
        self.cards["dismissed"].config(text=str(sum(1 for a in all_alerts if a["status"] == "DISMISSED")))

        self.snapshots = self.db.get_pending_snapshots(status="ALL")
        self.cards["pending_snaps"].config(text=str(sum(1 for s in self.snapshots if s["status"] == "PENDING")))

        filtered = self.db.get_security_alerts(
            status=self.status_var.get(),
            alert_type=self.type_var.get(),
            limit=300,
        )
        q = self.search_var.get().strip().lower()
        if q:
            filtered = [
                a for a in filtered
                if q in f"{a['alert_type']} {a['severity']} {a['message']} {a['status']} {a.get('track_id', '')}".lower()
            ]
        self.alerts = filtered

        self.tree.delete(*self.tree.get_children())
        for a in filtered:
            self.tree.insert(
                "",
                "end",
                values=(
                    a["id"],
                    a["date"],
                    a["time"],
                    a["alert_type"],
                    f"[{a['severity']}]",
                    a["track_id"] if a["track_id"] is not None else "-",
                    a["message"],
                    f"[{a['status']}]",
                    a.get("acknowledged_by") or "-",
                ),
                tags=(a["status"],),
            )

        self.snap_tree.delete(*self.snap_tree.get_children())
        for s in self.snapshots:
            self.snap_tree.insert(
                "",
                "end",
                values=(s["id"], s["track_id"], s["date"], s["time"], f"[{s['status']}]", s["snapshot_path"]),
            )

    def _selected_alert_id(self):
        sel = self.tree.selection()
        if not sel:
            return None
        return int(self.tree.item(sel[0])["values"][0])

    def acknowledge_selected(self):
        aid = self._selected_alert_id()
        if aid is None:
            messagebox.showwarning("Selection Required", "Please select an alert to acknowledge.")
            return
        self.db.acknowledge_security_alert(aid, acknowledged_by="Security Officer")
        self.refresh_data()

    def dismiss_selected(self):
        aid = self._selected_alert_id()
        if aid is None:
            messagebox.showwarning("Selection Required", "Please select an alert to dismiss.")
            return
        self.db.dismiss_security_alert(aid, acknowledged_by="Security Officer")
        self.refresh_data()

    def export_alerts_csv(self, file_path):
        """Export filtered security alerts to CSV."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["ID", "Date", "Time", "Alert Type", "Severity", "Track ID", "Message", "Status", "Acknowledged By", "Snapshot Path"])
            for a in self.alerts:
                writer.writerow([
                    a["id"],
                    a["date"],
                    a["time"],
                    a["alert_type"],
                    a["severity"],
                    a["track_id"],
                    a["message"],
                    a["status"],
                    a.get("acknowledged_by") or "",
                    a.get("snapshot_path") or "",
                ])
        return len(self.alerts)

    def export_csv_dialog(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile=f"security_alerts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if not file_path:
            return
        try:
            cnt = self.export_alerts_csv(file_path)
            messagebox.showinfo("Export Successful", f"Exported {cnt} security alerts to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Export Failed", str(e))


def open_security_alerts(parent=None, db_path=None):
    """Launch the Security Alerts GUI."""
    return SecurityAlertsWindow(parent=parent, db_path=db_path)


if __name__ == "__main__":
    app = SecurityAlertsWindow()
    app.root.mainloop()
