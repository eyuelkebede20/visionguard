"""
Executive Management Dashboard [LEGACY / DEPRECATED]
====================================================
Legacy Tkinter desktop viewer superseded by the Flask web console (/dashboard).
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


class ManagementDashboardWindow:
    """Tkinter Executive Management KPI Dashboard."""

    def __init__(self, parent=None, db_path=None, late_threshold="09:00:00"):
        self.db = DatabaseManager(db_path=db_path)
        self.late_threshold = late_threshold

        self.root = tk.Toplevel(parent) if parent else tk.Tk()
        self.root.title("Executive Management KPI Dashboard")
        self.root.geometry("1120x680")
        self.root.minsize(880, 520)
        self.root.configure(bg="#F1F5F9")

        self.kpis = {}
        self._build_ui()
        self.refresh_kpis()

    def _build_ui(self):
        # 1. Header
        header = tk.Frame(self.root, bg="#0F172A", pady=12)
        header.pack(fill="x")
        tk.Label(
            header,
            text="Executive Management KPI & Department Attendance Dashboard",
            font=("Arial", 16, "bold"),
            fg="#F8FAFC",
            bg="#0F172A",
        ).pack()

        # 2. Primary KPI Cards
        kpi_frame = tk.Frame(self.root, bg="#F1F5F9", pady=12)
        kpi_frame.pack(fill="x", padx=15)

        self.cards = {}
        card_defs = [
            ("total_employees", "TOTAL EMPLOYEES", "#1E3A8A"),
            ("present_today", "PRESENT TODAY", "#065F46"),
            ("absent_today", "ABSENT TODAY", "#991B1B"),
            ("current_occupancy", "CURRENT OCCUPANCY", "#3730A3"),
            ("attendance_rate", "ATTENDANCE RATE", "#0F766E"),
            ("active_alerts", "ACTIVE ALERTS", "#B45309"),
        ]
        for idx, (key, title, bg) in enumerate(card_defs):
            card = tk.Frame(kpi_frame, bg=bg, padx=12, pady=10, relief="ridge", bd=2)
            card.grid(row=0, column=idx, padx=5, sticky="nsew")
            kpi_frame.columnconfigure(idx, weight=1)
            tk.Label(card, text=title, font=("Arial", 8, "bold"), fg="#E2E8F0", bg=bg).pack()
            lbl = tk.Label(card, text="0", font=("Arial", 20, "bold"), fg="#FFFFFF", bg=bg)
            lbl.pack(pady=2)
            self.cards[key] = lbl

        # 3. Toolbar
        bar = tk.Frame(self.root, bg="#FFFFFF", pady=8, padx=10, relief="solid", bd=1)
        bar.pack(fill="x", padx=15, pady=(0, 8))

        tk.Label(bar, text="Date:", bg="#FFFFFF").pack(side="left", padx=4)
        self.date_var = tk.StringVar(value=datetime.now().strftime("%Y-%m-%d"))
        tk.Entry(bar, textvariable=self.date_var, width=12).pack(side="left", padx=4)

        tk.Label(bar, text="Search Department:", bg="#FFFFFF").pack(side="left", padx=8)
        self.dept_search_var = tk.StringVar()
        se = tk.Entry(bar, textvariable=self.dept_search_var, width=18)
        se.pack(side="left", padx=4)
        se.bind("<KeyRelease>", lambda e: self.populate_table())

        tk.Button(bar, text="Refresh KPIs", command=self.refresh_kpis, bg="#2563EB", fg="white", font=("Arial", 9, "bold"), padx=10).pack(side="right", padx=4)
        tk.Button(bar, text="Export KPI CSV", command=self.export_csv_dialog, bg="#059669", fg="white", font=("Arial", 9, "bold"), padx=10).pack(side="right", padx=4)

        # 4. Department Attendance Breakdown Table
        tbl_frame = tk.LabelFrame(
            self.root,
            text="Department Attendance Breakdown",
            font=("Arial", 10, "bold"),
            bg="#FFFFFF",
            padx=8,
            pady=8,
        )
        tbl_frame.pack(fill="both", expand=True, padx=15, pady=(0, 12))

        cols = ("Department", "TotalStaff", "Present", "Absent", "Late", "OnTime", "AttendanceRate", "HealthBadge")
        self.tree = ttk.Treeview(tbl_frame, columns=cols, show="headings", selectmode="browse")
        widths = {"Department": 180, "TotalStaff": 95, "Present": 90, "Absent": 90, "Late": 80, "OnTime": 90, "AttendanceRate": 130, "HealthBadge": 130}
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=widths[c], anchor="center")

        self.tree.tag_configure("GOOD", background="#DCFCE7", foreground="#166534")
        self.tree.tag_configure("WARN", background="#FEF3C7", foreground="#92400E")
        self.tree.tag_configure("LOW", background="#FEE2E2", foreground="#991B1B")

        sb = ttk.Scrollbar(tbl_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def refresh_kpis(self):
        """Fetch management KPIs from DatabaseManager and update UI."""
        date_val = self.date_var.get().strip() or datetime.now().strftime("%Y-%m-%d")
        self.kpis = self.db.get_management_kpis(date_str=date_val, late_threshold=self.late_threshold)

        self.cards["total_employees"].config(text=str(self.kpis["total_employees"]))
        self.cards["present_today"].config(text=str(self.kpis["present_today"]))
        self.cards["absent_today"].config(text=str(self.kpis["absent_today"]))
        self.cards["current_occupancy"].config(text=str(self.kpis["current_occupancy"]))
        self.cards["attendance_rate"].config(text=f"{self.kpis['attendance_rate']:.1f}%")
        self.cards["active_alerts"].config(text=str(self.kpis["active_alerts"]))

        self.populate_table()

    def populate_table(self):
        self.tree.delete(*self.tree.get_children())
        q = self.dept_search_var.get().strip().lower()
        dept_stats = self.kpis.get("department_stats", {})

        for dept in sorted(dept_stats.keys()):
            if q and q not in dept.lower():
                continue
            st = dept_stats[dept]
            rate = st["attendance_rate"]
            if rate >= 80.0:
                tag, badge = "GOOD", "[OPTIMAL]"
            elif rate >= 50.0:
                tag, badge = "WARN", "[MODERATE]"
            else:
                tag, badge = "LOW", "[LOW]"

            self.tree.insert(
                "",
                "end",
                values=(
                    dept,
                    st["total"],
                    st["present"],
                    st["absent"],
                    st["late"],
                    st["on_time"],
                    f"{rate:.1f}%",
                    badge,
                ),
                tags=(tag,),
            )

    def export_kpi_csv(self, file_path):
        """Export KPI summary and department breakdown to CSV."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        dept_stats = self.kpis.get("department_stats", {})
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Date", "Total Employees", "Present Today", "Absent Today", "Current Occupancy", "Attendance Rate %", "Active Alerts"])
            writer.writerow([
                self.kpis.get("date", ""),
                self.kpis.get("total_employees", 0),
                self.kpis.get("present_today", 0),
                self.kpis.get("absent_today", 0),
                self.kpis.get("current_occupancy", 0),
                self.kpis.get("attendance_rate", 0.0),
                self.kpis.get("active_alerts", 0),
            ])
            writer.writerow([])
            writer.writerow(["Department", "Total Staff", "Present", "Absent", "Late", "On Time", "Attendance Rate %"])
            for dept in sorted(dept_stats.keys()):
                st = dept_stats[dept]
                writer.writerow([dept, st["total"], st["present"], st["absent"], st["late"], st["on_time"], st["attendance_rate"]])
        return len(dept_stats)

    def export_csv_dialog(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile=f"management_kpi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if not file_path:
            return
        try:
            self.export_kpi_csv(file_path)
            messagebox.showinfo("Export Successful", f"Exported management KPI report to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Export Failed", str(e))


def open_management_dashboard(parent=None, db_path=None):
    """Launch the Executive Management KPI Dashboard."""
    return ManagementDashboardWindow(parent=parent, db_path=db_path)


if __name__ == "__main__":
    app = ManagementDashboardWindow()
    app.root.mainloop()
