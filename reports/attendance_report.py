"""
Attendance Analytics & Reporting GUI [LEGACY / DEPRECATED]
========================================================
Legacy Tkinter desktop viewer superseded by the Flask web console (/attendance).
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


class AttendanceReportWindow:
    """Interactive Tkinter Attendance Analytics & Reporting dashboard."""

    def __init__(self, parent=None, db_path=None, late_threshold="09:00:00"):
        self.db = DatabaseManager(db_path=db_path)
        self.late_threshold = late_threshold

        self.root = tk.Toplevel(parent) if parent else tk.Tk()
        self.root.title("Attendance Analytics & Employee Reporting")
        self.root.geometry("1180x700")
        self.root.minsize(920, 560)
        self.root.configure(bg="#F1F5F9")

        self.current_records = []
        self._build_ui()
        self.refresh_data()

    def _build_ui(self):
        # 1. Title Banner
        header = tk.Frame(self.root, bg="#0F172A", pady=12)
        header.pack(fill="x")
        tk.Label(
            header,
            text="Attendance Analytics, Punctuality & Absenteeism Report",
            font=("Arial", 16, "bold"),
            fg="#F8FAFC",
            bg="#0F172A",
        ).pack()

        # 2. KPI Summary Cards
        kpi_frame = tk.Frame(self.root, bg="#F1F5F9", pady=10)
        kpi_frame.pack(fill="x", padx=15)

        self.cards = {}
        card_defs = [
            ("total", "TOTAL STAFF", "#1E3A8A"),
            ("present", "PRESENT TODAY", "#065F46"),
            ("absent", "ABSENT TODAY", "#991B1B"),
            ("rate", "ATTENDANCE RATE", "#0F766E"),
            ("late", "LATE ARRIVALS", "#B45309"),
            ("on_time", "ON TIME", "#15803D"),
        ]
        for idx, (key, title, bg) in enumerate(card_defs):
            card = tk.Frame(kpi_frame, bg=bg, padx=12, pady=8, relief="ridge", bd=2)
            card.grid(row=0, column=idx, padx=5, sticky="nsew")
            kpi_frame.columnconfigure(idx, weight=1)
            tk.Label(card, text=title, font=("Arial", 8, "bold"), fg="#E2E8F0", bg=bg).pack()
            val_lbl = tk.Label(card, text="0", font=("Arial", 18, "bold"), fg="#FFFFFF", bg=bg)
            val_lbl.pack()
            self.cards[key] = val_lbl

        # 3. Search & Multi-Filter Toolbar
        filter_frame = tk.LabelFrame(
            self.root,
            text="Search & Filters (Date, Name, ID, Department, Status)",
            font=("Arial", 9, "bold"),
            bg="#FFFFFF",
            padx=10,
            pady=8,
        )
        filter_frame.pack(fill="x", padx=15, pady=(0, 8))

        self.date_var = tk.StringVar(value=datetime.now().strftime("%Y-%m-%d"))
        self.search_var = tk.StringVar()
        self.name_var = tk.StringVar()
        self.emp_id_var = tk.StringVar()
        self.dept_var = tk.StringVar(value="ALL")
        self.status_var = tk.StringVar(value="ALL")

        tk.Label(filter_frame, text="Date:", bg="#FFFFFF").grid(row=0, column=0, padx=4, sticky="w")
        date_entry = tk.Entry(filter_frame, textvariable=self.date_var, width=12)
        date_entry.grid(row=0, column=1, padx=4)

        tk.Label(filter_frame, text="Search:", bg="#FFFFFF").grid(row=0, column=2, padx=4, sticky="w")
        search_entry = tk.Entry(filter_frame, textvariable=self.search_var, width=16)
        search_entry.grid(row=0, column=3, padx=4)
        search_entry.bind("<KeyRelease>", lambda e: self.apply_filters())

        tk.Label(filter_frame, text="Name:", bg="#FFFFFF").grid(row=0, column=4, padx=4, sticky="w")
        name_entry = tk.Entry(filter_frame, textvariable=self.name_var, width=14)
        name_entry.grid(row=0, column=5, padx=4)
        name_entry.bind("<KeyRelease>", lambda e: self.apply_filters())

        tk.Label(filter_frame, text="Emp ID:", bg="#FFFFFF").grid(row=0, column=6, padx=4, sticky="w")
        id_entry = tk.Entry(filter_frame, textvariable=self.emp_id_var, width=10)
        id_entry.grid(row=0, column=7, padx=4)
        id_entry.bind("<KeyRelease>", lambda e: self.apply_filters())

        tk.Label(filter_frame, text="Department:", bg="#FFFFFF").grid(row=0, column=8, padx=4, sticky="w")
        self.dept_combo = ttk.Combobox(filter_frame, textvariable=self.dept_var, values=["ALL"], width=12, state="readonly")
        self.dept_combo.grid(row=0, column=9, padx=4)
        self.dept_combo.bind("<<ComboboxSelected>>", lambda e: self.apply_filters())

        tk.Label(filter_frame, text="Status:", bg="#FFFFFF").grid(row=0, column=10, padx=4, sticky="w")
        status_combo = ttk.Combobox(
            filter_frame,
            textvariable=self.status_var,
            values=["ALL", "ON TIME", "LATE", "ABSENT"],
            width=10,
            state="readonly",
        )
        status_combo.grid(row=0, column=11, padx=4)
        status_combo.bind("<<ComboboxSelected>>", lambda e: self.apply_filters())

        btn_frame = tk.Frame(filter_frame, bg="#FFFFFF")
        btn_frame.grid(row=1, column=0, columnspan=12, sticky="e", pady=(8, 0))

        tk.Button(
            btn_frame, text="View Absent Staff", command=self.show_absent_only,
            bg="#DC2626", fg="white", font=("Arial", 9, "bold"), padx=10
        ).pack(side="left", padx=4)
        tk.Button(
            btn_frame, text="Reset Filters", command=self.reset_filters,
            bg="#64748B", fg="white", font=("Arial", 9, "bold"), padx=10
        ).pack(side="left", padx=4)
        tk.Button(
            btn_frame, text="Refresh", command=self.refresh_data,
            bg="#2563EB", fg="white", font=("Arial", 9, "bold"), padx=10
        ).pack(side="left", padx=4)
        tk.Button(
            btn_frame, text="Export CSV", command=self.export_csv_dialog,
            bg="#059669", fg="white", font=("Arial", 9, "bold"), padx=10
        ).pack(side="left", padx=4)

        # 4. Attendance & Absenteeism Table with Status Badges
        table_frame = tk.Frame(self.root, bg="#FFFFFF", bd=1, relief="solid")
        table_frame.pack(fill="both", expand=True, padx=15, pady=(0, 12))

        cols = ("ID", "EmployeeID", "FullName", "Department", "Position", "Date", "Time", "Status", "LateMinutes")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", selectmode="browse")
        headers = {
            "ID": ("Record ID", 75),
            "EmployeeID": ("Employee ID", 105),
            "FullName": ("Full Name", 200),
            "Department": ("Department", 130),
            "Position": ("Position", 120),
            "Date": ("Date", 100),
            "Time": ("Arrival Time", 100),
            "Status": ("Status Badge", 110),
            "LateMinutes": ("Late (min)", 95),
        }
        for col, (label, width) in headers.items():
            self.tree.heading(col, text=label)
            self.tree.column(col, width=width, anchor="center")

        self.tree.tag_configure("ON TIME", background="#DCFCE7", foreground="#166534")
        self.tree.tag_configure("LATE", background="#FEF3C7", foreground="#92400E")
        self.tree.tag_configure("ABSENT", background="#FEE2E2", foreground="#991B1B")

        sb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def refresh_data(self):
        """Reload KPI cards, department options, and attendance records."""
        date_val = self.date_var.get().strip() or datetime.now().strftime("%Y-%m-%d")
        summary_date = datetime.now().strftime("%Y-%m-%d") if date_val.upper() == "ALL" else date_val

        summary = self.db.get_daily_attendance_summary(date_str=summary_date, late_threshold=self.late_threshold)
        self.cards["total"].config(text=str(summary["total_employees"]))
        self.cards["present"].config(text=str(summary["present_count"]))
        self.cards["absent"].config(text=str(summary["absent_count"]))
        self.cards["rate"].config(text=f"{summary['attendance_rate']:.1f}%")
        self.cards["late"].config(text=str(summary["late_count"]))
        self.cards["on_time"].config(text=str(summary["on_time_count"]))

        depts = sorted({(e.get("department") or "").strip() for e in self.db.get_all_employees() if (e.get("department") or "").strip()})
        self.dept_combo["values"] = ["ALL"] + depts

        self.apply_filters()

    def apply_filters(self):
        """Query and populate the Treeview with active filters and status badges."""
        date_val = self.date_var.get().strip() or None
        records = self.db.get_attendance_records(
            date_str=date_val,
            search_query=self.search_var.get().strip(),
            employee_id=self.emp_id_var.get().strip(),
            department=self.dept_var.get().strip(),
            status_filter=self.status_var.get().strip(),
            late_threshold=self.late_threshold,
        )
        name_q = self.name_var.get().strip().lower()
        if name_q:
            records = [r for r in records if name_q in str(r.get("name", "")).lower()]

        self.current_records = records
        self.tree.delete(*self.tree.get_children())
        for r in records:
            badge_text = f"[{r['status']}]"
            self.tree.insert(
                "",
                "end",
                values=(
                    r["id"],
                    r["employee_id"],
                    r["name"],
                    r["department"],
                    r["position"],
                    r["date"],
                    r["time"],
                    badge_text,
                    r["late_minutes"],
                ),
                tags=(r["status"],),
            )

    def show_absent_only(self):
        """Switch filter to show absent employees for the selected date."""
        if self.date_var.get().strip().upper() == "ALL" or not self.date_var.get().strip():
            self.date_var.set(datetime.now().strftime("%Y-%m-%d"))
        self.status_var.set("ABSENT")
        self.apply_filters()

    def reset_filters(self):
        self.date_var.set(datetime.now().strftime("%Y-%m-%d"))
        self.search_var.set("")
        self.name_var.set("")
        self.emp_id_var.set("")
        self.dept_var.set("ALL")
        self.status_var.set("ALL")
        self.refresh_data()

    def export_attendance_csv(self, file_path):
        """Export current filtered attendance rows to a CSV file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Record ID", "Employee ID", "Full Name", "Department", "Position", "Date", "Arrival Time", "Status", "Late Minutes"])
            for r in self.current_records:
                writer.writerow([
                    r["id"],
                    r["employee_id"],
                    r["name"],
                    r["department"],
                    r["position"],
                    r["date"],
                    r["time"],
                    r["status"],
                    r["late_minutes"],
                ])
        return len(self.current_records)

    def export_csv_dialog(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile=f"attendance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if not file_path:
            return
        try:
            count = self.export_attendance_csv(file_path)
            messagebox.showinfo("Export Successful", f"Exported {count} attendance records to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Export Failed", str(e))


def open_attendance_report(parent=None, db_path=None):
    """Launch the Attendance Analytics & Reporting GUI."""
    return AttendanceReportWindow(parent=parent, db_path=db_path)


if __name__ == "__main__":
    app = AttendanceReportWindow()
    app.root.mainloop()
