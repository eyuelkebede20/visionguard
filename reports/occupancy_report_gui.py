"""
Occupancy & Recognition Event Report GUI [LEGACY / DEPRECATED]
==============================================================
Legacy Tkinter desktop viewer superseded by the Flask web console (/occupancy, /recognition).
Retained for backwards compatibility with main.py; queries DatabaseManager directly.
"""

import csv
import os
import sys
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from database.db_manager import DatabaseManager


class OccupancyReportWindow:
    """Tkinter window displaying occupancy log, recognition events, and statistics."""

    def __init__(self, parent=None, db_path=None):
        self.db = DatabaseManager(db_path=db_path)

        self.root = tk.Toplevel(parent) if parent else tk.Tk()
        self.root.title("Occupancy & Recognition Event Report")
        self.root.geometry("1160x680")
        self.root.minsize(880, 520)
        self.root.configure(bg="#F1F5F9")

        self.all_events = []
        self.filtered_events = []
        self._build_ui()
        self.refresh_data()

    def _build_ui(self):
        # 1. Title Banner
        title_frame = tk.Frame(self.root, bg="#1E293B", pady=10)
        title_frame.pack(fill="x")
        tk.Label(
            title_frame,
            text="Institutional Occupancy & Recognition Event Analytics",
            font=("Arial", 16, "bold"),
            fg="#F8FAFC",
            bg="#1E293B",
        ).pack()

        # 2. Stats Dashboard Cards
        self.stats_frame = tk.Frame(self.root, bg="#F1F5F9", pady=10)
        self.stats_frame.pack(fill="x", padx=15)

        self.cards = {}
        card_configs = [
            ("occupancy", "CURRENT OCCUPANCY", "#1E40AF"),
            ("known", "KNOWN INSIDE", "#065F46"),
            ("unknown", "UNKNOWN INSIDE", "#92400E"),
            ("entries", "TOTAL ENTRIES", "#115E59"),
            ("exits", "TOTAL EXITS", "#991B1B"),
            ("peak", "PEAK OCCUPANCY", "#581C87"),
        ]

        for i, (key, label, bg_color) in enumerate(card_configs):
            frame = tk.Frame(self.stats_frame, bg=bg_color, padx=12, pady=8, relief="ridge", bd=2)
            frame.grid(row=0, column=i, padx=5, sticky="nsew")
            self.stats_frame.columnconfigure(i, weight=1)

            tk.Label(frame, text=label, font=("Arial", 8, "bold"), fg="#E2E8F0", bg=bg_color).pack()
            lbl_val = tk.Label(frame, text="0", font=("Arial", 18, "bold"), fg="#FFFFFF", bg=bg_color)
            lbl_val.pack()
            self.cards[key] = lbl_val

        # 3. Filter & Search Controls
        filter_frame = tk.LabelFrame(
            self.root,
            text="Occupancy & Recognition Event Filters",
            font=("Arial", 9, "bold"),
            bg="#FFFFFF",
            padx=10,
            pady=8,
        )
        filter_frame.pack(fill="x", padx=15, pady=(0, 8))

        tk.Label(filter_frame, text="Date (or ALL):", bg="#FFFFFF").pack(side="left", padx=4)
        self.date_filter_var = tk.StringVar(value="ALL")
        date_entry = tk.Entry(filter_frame, textvariable=self.date_filter_var, width=12)
        date_entry.pack(side="left", padx=4)

        tk.Label(filter_frame, text="Search:", bg="#FFFFFF").pack(side="left", padx=6)
        self.search_var = tk.StringVar()
        search_entry = tk.Entry(filter_frame, textvariable=self.search_var, width=18)
        search_entry.pack(side="left", padx=4)
        search_entry.bind("<KeyRelease>", lambda e: self.filter_data())

        tk.Label(filter_frame, text="Event:", bg="#FFFFFF").pack(side="left", padx=6)
        self.event_filter_var = tk.StringVar(value="ALL")
        cb_event = ttk.Combobox(filter_frame, textvariable=self.event_filter_var, values=["ALL", "ENTRY", "EXIT"], width=9, state="readonly")
        cb_event.pack(side="left", padx=4)
        cb_event.bind("<<ComboboxSelected>>", lambda e: self.filter_data())

        tk.Label(filter_frame, text="Recognition:", bg="#FFFFFF").pack(side="left", padx=6)
        self.person_filter_var = tk.StringVar(value="ALL")
        cb_person = ttk.Combobox(filter_frame, textvariable=self.person_filter_var, values=["ALL", "KNOWN", "UNKNOWN"], width=10, state="readonly")
        cb_person.pack(side="left", padx=4)
        cb_person.bind("<<ComboboxSelected>>", lambda e: self.filter_data())

        tk.Button(filter_frame, text="Refresh Data", command=self.refresh_data, bg="#2563EB", fg="white", font=("Arial", 9, "bold"), padx=10).pack(side="right", padx=4)
        tk.Button(filter_frame, text="Export CSV", command=self.export_csv, bg="#059669", fg="white", font=("Arial", 9, "bold"), padx=10).pack(side="right", padx=4)

        # 4. Treeview Table with Recognition & Event Badges
        table_frame = tk.Frame(self.root, bg="#FFFFFF", bd=1, relief="solid")
        table_frame.pack(fill="both", expand=True, padx=15, pady=(0, 12))

        columns = ("ID", "Date", "Time", "TrackID", "EventType", "PersonType", "PersonID", "PersonName", "Department", "OccupancyAfter", "Confidence")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="browse")

        headers = {
            "ID": ("ID", 60),
            "Date": ("Date", 90),
            "Time": ("Time", 80),
            "TrackID": ("Track", 65),
            "EventType": ("Event", 85),
            "PersonType": ("Recognition", 95),
            "PersonID": ("Person ID", 90),
            "PersonName": ("Name", 170),
            "Department": ("Department", 110),
            "OccupancyAfter": ("Occupancy", 80),
            "Confidence": ("Confidence", 85),
        }

        for col, (text, width) in headers.items():
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor="center")

        self.tree.tag_configure("KNOWN", background="#DCFCE7", foreground="#166534")
        self.tree.tag_configure("UNKNOWN", background="#FEF3C7", foreground="#92400E")

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)

        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def refresh_data(self):
        """Fetch latest database summary and recognition/occupancy records."""
        date_q = self.date_filter_var.get().strip() or "ALL"
        summary_date = datetime.now().strftime("%Y-%m-%d") if date_q.upper() == "ALL" else date_q
        summary = self.db.get_daily_summary(date_str=summary_date)
        self.cards["occupancy"].config(text=str(summary.get("current_occupancy", 0)))
        self.cards["known"].config(text=str(summary.get("known_inside", 0)))
        self.cards["unknown"].config(text=str(summary.get("unknown_inside", 0)))
        self.cards["entries"].config(text=str(summary.get("total_entries", 0)))
        self.cards["exits"].config(text=str(summary.get("total_exits", 0)))
        self.cards["peak"].config(text=str(summary.get("peak_occupancy", 0)))

        self.all_events = self.db.get_recognition_events(date_str=date_q, limit=500)
        self.filter_data()

    def filter_data(self):
        """Apply active combobox and search filters to the treeview rows."""
        self.tree.delete(*self.tree.get_children())
        evt_filter = self.event_filter_var.get()
        p_filter = self.person_filter_var.get()
        q = self.search_var.get().strip().lower()
        date_q = self.date_filter_var.get().strip()

        self.filtered_events = []
        for evt in self.all_events:
            if date_q and date_q.upper() != "ALL" and evt["date"] != date_q:
                continue
            if evt_filter != "ALL" and evt["event_type"] != evt_filter:
                continue
            if p_filter != "ALL" and evt["person_type"] != p_filter:
                continue
            if q:
                hay = f"{evt['track_id']} {evt['person_id']} {evt['person_name']} {evt.get('department', '')} {evt['event_type']}".lower()
                if q not in hay:
                    continue

            self.filtered_events.append(evt)
            conf_str = f"{evt['confidence']:.1f}" if evt.get("confidence") else "N/A"
            self.tree.insert(
                "",
                "end",
                values=(
                    evt["id"],
                    evt["date"],
                    evt["time"],
                    evt["track_id"],
                    f"[{evt['event_type']}]",
                    f"[{evt['person_type']}]",
                    evt["person_id"],
                    evt["person_name"],
                    evt.get("department", ""),
                    evt["current_occupancy"],
                    conf_str,
                ),
                tags=(evt["person_type"],),
            )

    def export_csv_to_path(self, file_path):
        """Export current filtered occupancy & recognition records to CSV."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["ID", "Date", "Time", "Track ID", "Event Type", "Recognition", "Person ID", "Name", "Department", "Occupancy After", "Confidence"])
            for evt in self.filtered_events:
                writer.writerow([
                    evt["id"],
                    evt["date"],
                    evt["time"],
                    evt["track_id"],
                    evt["event_type"],
                    evt["person_type"],
                    evt["person_id"],
                    evt["person_name"],
                    evt.get("department", ""),
                    evt["current_occupancy"],
                    f"{evt['confidence']:.1f}" if evt.get("confidence") else "N/A",
                ])
        return len(self.filtered_events)

    def export_csv(self):
        """Prompt user and export filtered occupancy & recognition events to CSV."""
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile=f"occupancy_recognition_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if not file_path:
            return
        try:
            count = self.export_csv_to_path(file_path)
            messagebox.showinfo("Export Successful", f"Saved {count} records to {file_path}")
        except Exception as e:
            messagebox.showerror("Export Failed", str(e))


def open_occupancy_report(parent=None, db_path=None):
    """Launch the occupancy & recognition report window."""
    return OccupancyReportWindow(parent=parent, db_path=db_path)


if __name__ == "__main__":
    app = OccupancyReportWindow()
    app.root.mainloop()
