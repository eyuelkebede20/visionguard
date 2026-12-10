import argparse
import os
import sqlite3
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox

import cv2

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from database.db_manager import DatabaseManager, DuplicatePersonError, get_face_database_dir
from models.recognition.train_model import train_face_model
from registration.capture_face import _load_biometric_checker, detect_duplicate_face_identity


def probe_camera_for_existing_employee(camera_index=0, max_frames=3):
    """
    Quickly inspect the camera when opening Register Staff standalone to detect if an
    already-enrolled employee is present in front of the camera. Returns employee_id or None.
    """
    rec, lmap, cascade = _load_biometric_checker()
    if rec is None or cascade is None or not lmap:
        return None
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        return None
    try:
        for _ in range(max_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            matched_id, _ = detect_duplicate_face_identity(
                frame,
                target_employee_id="",
                recognizer=rec,
                label_map=lmap,
                face_cascade=cascade,
                threshold=105.0,
            )
            if matched_id:
                return matched_id
    finally:
        cap.release()
    return None


class EmployeeRegistrationApp:
    """Tkinter GUI for automatic-ID employee registration, updating, and face enrollment workflow."""

    def __init__(
        self,
        root=None,
        db_path=None,
        face_db_dir=None,
        recognized_id=None,
        enable_biometric_probe=True,
    ):
        self.db = DatabaseManager(db_path=db_path)
        self.face_db_dir = face_db_dir or get_face_database_dir()
        self.last_registered_id = None
        self.editing_existing = False
        self.detected_biometric_id = None
        self.detected_biometric_name = None

        self.root = root or tk.Tk()
        self.root.title("Employee Registration & Face Enrollment")
        self.root.geometry("560x580")
        self.root.resizable(False, False)

        self.employee_id_var = tk.StringVar()
        self.lookup_id_var = tk.StringVar()
        self.name_var = tk.StringVar()
        self.department_var = tk.StringVar()
        self.position_var = tk.StringVar()
        self.banner_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Ready to register new employee.")

        self._build_ui()

        initial_recognized = (recognized_id or "").strip() or None
        if not initial_recognized and enable_biometric_probe:
            initial_recognized = probe_camera_for_existing_employee()

        if initial_recognized and self._apply_recognized_employee_suggestion(initial_recognized):
            pass
        else:
            self.refresh_next_employee_id()

    def _build_ui(self):
        tk.Label(
            self.root,
            text="Employee Registration & Uniqueness Control",
            font=("Arial", 14, "bold")
        ).pack(pady=(12, 8))

        self.banner_frame = tk.Frame(self.root, bg="#FEF3C7", padx=12, pady=6, relief="solid", bd=1)
        self.banner_label = tk.Label(
            self.banner_frame,
            textvariable=self.banner_var,
            bg="#FEF3C7",
            fg="#92400E",
            font=("Arial", 9, "bold"),
            wraplength=500,
            justify="left",
        )
        self.banner_label.pack(fill="x")

        self.lookup_bar = tk.Frame(self.root, padx=25)
        self.lookup_bar.pack(fill="x", pady=(0, 6))
        tk.Label(self.lookup_bar, text="Load Existing ID:", anchor="w").pack(side="left")
        tk.Entry(self.lookup_bar, textvariable=self.lookup_id_var, width=14).pack(side="left", padx=6)
        tk.Button(
            self.lookup_bar,
            text="Load for Update",
            bg="#0F766E",
            fg="white",
            font=("Arial", 9, "bold"),
            command=self.load_selected_employee
        ).pack(side="left", padx=4)
        tk.Button(
            self.lookup_bar,
            text="New Mode",
            bg="#64748B",
            fg="white",
            font=("Arial", 9, "bold"),
            command=self.reset_to_new_mode
        ).pack(side="left", padx=4)

        form = tk.Frame(self.root, padx=25)
        form.pack(fill="x")

        tk.Label(form, text="Employee ID (Unique / Auto-Generated)", anchor="w").pack(fill="x", pady=(4, 2))
        self.id_entry = tk.Entry(
            form,
            textvariable=self.employee_id_var,
            width=45,
            state="readonly",
            readonlybackground="#E2E8F0",
            fg="#0F172A",
            font=("Arial", 10, "bold")
        )
        self.id_entry.pack(fill="x")

        tk.Label(form, text="Full Name *", anchor="w").pack(fill="x", pady=(10, 2))
        self.name_entry = tk.Entry(form, textvariable=self.name_var, width=45)
        self.name_entry.pack(fill="x")
        self.name_entry.bind("<KeyRelease>", self._on_name_changed)

        tk.Label(form, text="Department", anchor="w").pack(fill="x", pady=(10, 2))
        self.department_entry = tk.Entry(form, textvariable=self.department_var, width=45)
        self.department_entry.pack(fill="x")

        tk.Label(form, text="Position", anchor="w").pack(fill="x", pady=(10, 2))
        self.position_entry = tk.Entry(form, textvariable=self.position_var, width=45)
        self.position_entry.pack(fill="x")

        btn_frame = tk.Frame(self.root, pady=16)
        btn_frame.pack()

        tk.Button(
            btn_frame,
            text="Save Employee",
            bg="#16A34A",
            fg="white",
            font=("Arial", 10, "bold"),
            width=16,
            command=self.save_employee
        ).grid(row=0, column=0, padx=6, pady=4)

        tk.Button(
            btn_frame,
            text="Save & Capture Face",
            bg="#2563EB",
            fg="white",
            font=("Arial", 10, "bold"),
            width=18,
            command=self.save_and_enroll
        ).grid(row=0, column=1, padx=6, pady=4)

        tk.Button(
            btn_frame,
            text="Update Existing",
            bg="#D97706",
            fg="white",
            font=("Arial", 10, "bold"),
            width=16,
            command=self.update_existing_employee
        ).grid(row=1, column=0, padx=6, pady=4)

        tk.Button(
            btn_frame,
            text="Train Face Model",
            bg="#7C3AED",
            fg="white",
            font=("Arial", 10, "bold"),
            width=18,
            command=self.retrain_model
        ).grid(row=1, column=1, padx=6, pady=4)

        tk.Label(
            self.root,
            textvariable=self.status_var,
            fg="#334155",
            font=("Arial", 9),
            wraplength=490
        ).pack(pady=(4, 10))

    def _show_banner(self, text):
        """Display the prominent inline duplicate/recognition notice banner."""
        self.banner_var.set(text)
        if not self.banner_frame.winfo_ismapped():
            self.banner_frame.pack(fill="x", padx=25, pady=(0, 8), before=self.lookup_bar)

    def _hide_banner(self):
        """Hide the inline notice banner when no warning is active."""
        self.banner_var.set("")
        if self.banner_frame.winfo_ismapped():
            self.banner_frame.pack_forget()

    def _apply_recognized_employee_suggestion(self, employee_id):
        """
        When a recognized enrolled employee already exists, automatically switch to
        Update Existing mode and display their existing ID and name.
        """
        emp = self.db.get_employee(employee_id)
        if not emp:
            return False
        self.detected_biometric_id = emp["employee_id"]
        self.detected_biometric_name = emp["name"]
        self.load_employee_for_update(emp["employee_id"])
        self._show_banner(
            f"RECOGNIZED ENROLLED EMPLOYEE: {emp['employee_id']} - {emp['name']} "
            f"({emp.get('department') or '-'} / {emp.get('position') or '-'})\n"
            f"Suggested Mode: UPDATE EXISTING (prevents accidental duplicate enrollment)."
        )
        return True

    def _on_name_changed(self, _event=None):
        """Warn inline if typed Full Name matches an existing employee while in New Mode."""
        if self.editing_existing:
            return
        typed = self.name_var.get().strip()
        if not typed:
            if self.detected_biometric_id:
                self._show_banner(
                    f"BIOMETRIC WARNING: Recognized {self.detected_biometric_id} "
                    f"({self.detected_biometric_name}). Only create a new ID for a DIFFERENT person."
                )
            else:
                self._hide_banner()
            return
        matches = self.db.find_matching_employees(
            typed, self.department_var.get().strip(), self.position_var.get().strip()
        )
        if matches:
            m = matches[0]
            self._show_banner(
                f"EXISTING EMPLOYEE MATCH: {m['employee_id']} - {m['name']} "
                f"({m.get('department') or '-'} / {m.get('position') or '-'}). "
                f"Use 'Load for Update' instead of creating a duplicate ID."
            )
        elif not self.detected_biometric_id:
            self._hide_banner()

    def refresh_next_employee_id(self):
        """Populate the read-only Employee ID field with the next sequential ID."""
        next_id = self.db.generate_next_employee_id(face_db_dir=self.face_db_dir)
        self.employee_id_var.set(next_id)
        return next_id

    def load_employee_for_update(self, employee_id):
        """Switch the form into update mode for an existing employee ID."""
        emp = self.db.get_employee(employee_id)
        if not emp:
            return False
        self.editing_existing = True
        self.employee_id_var.set(emp["employee_id"])
        self.lookup_id_var.set(emp["employee_id"])
        self.name_var.set(emp.get("name", ""))
        self.department_var.set(emp.get("department", ""))
        self.position_var.set(emp.get("position", ""))
        self.status_var.set(
            f"Update Mode: {emp['employee_id']} ({emp['name']}). "
            f"Click 'Update Existing' or 'Save & Capture Face' to update without creating a new ID."
        )
        return True

    def load_selected_employee(self):
        """Load employee entered in the lookup box for update."""
        eid = self.lookup_id_var.get().strip()
        if not eid or not self.load_employee_for_update(eid):
            messagebox.showwarning("Not Found", f"Employee ID '{eid}' was not found.")
            self.status_var.set(f"Employee ID '{eid}' not found.")

    def reset_to_new_mode(self):
        """Clear form fields and switch back to new-employee registration mode."""
        self.editing_existing = False
        self.lookup_id_var.set("")
        self.name_var.set("")
        self.department_var.set("")
        self.position_var.set("")
        next_id = self.refresh_next_employee_id()
        if self.detected_biometric_id:
            self._show_banner(
                f"BIOMETRIC IDENTITY WARNING: Camera recognized {self.detected_biometric_id} "
                f"({self.detected_biometric_name}). Do NOT create {next_id} for the same person!"
            )
            self.status_var.set(
                f"New Mode ({next_id}) - Warning: {self.detected_biometric_id} "
                f"({self.detected_biometric_name}) was recognized."
            )
        else:
            self._hide_banner()
            self.status_var.set(f"New Registration Mode ready. Next ID: {next_id}")

    def update_existing_employee(self, show_popup=True):
        """Update the currently loaded existing employee instead of creating a duplicate ID."""
        current_id = self.employee_id_var.get().strip()
        name = self.name_var.get().strip()
        department = self.department_var.get().strip()
        position = self.position_var.get().strip()

        if not self.editing_existing or not self.db.employee_exists(current_id):
            msg = "Load an existing Employee ID first (e.g. Emp001) to update it."
            if show_popup:
                messagebox.showwarning("Update Mode Required", msg)
            self.status_var.set(msg)
            return None

        if not name:
            if show_popup:
                messagebox.showerror("Error", "Full Name is required.")
            self.status_var.set("Error: Full Name is required.")
            return None

        record = self.db.update_employee(
            employee_id=current_id,
            name=name,
            department=department,
            position=position,
            face_db_dir=self.face_db_dir,
        )
        self.last_registered_id = record["employee_id"]
        self.status_var.set(
            f"Updated existing employee {record['employee_id']} ({record['name']}). No duplicate ID created."
        )
        if show_popup:
            messagebox.showinfo(
                "Updated",
                f"Existing employee {record['employee_id']} updated successfully.\n"
                f"Face folder: {record['face_folder']}"
            )
        return record

    def save_employee(self, show_popup=True, allow_same_name=False, confirm_distinct_biometric=False):
        """Validate inputs, warn on recognized biometric identity, block duplicates, and save."""
        if self.editing_existing:
            return self.update_existing_employee(show_popup=show_popup)

        name = self.name_var.get().strip()
        department = self.department_var.get().strip()
        position = self.position_var.get().strip()
        current_id = self.employee_id_var.get().strip()

        if not name:
            if show_popup:
                messagebox.showerror("Error", "Full Name is required.")
            self.status_var.set("Error: Full Name is required.")
            return None

        if self.detected_biometric_id and not confirm_distinct_biometric:
            bio_id = self.detected_biometric_id
            bio_name = self.detected_biometric_name or bio_id
            if show_popup:
                proceed_new = messagebox.askyesno(
                    "Same Biometric Identity Warning",
                    f"An already-enrolled employee was recognized on camera:\n"
                    f"  Existing ID   : {bio_id}\n"
                    f"  Existing Name : {bio_name}\n\n"
                    f"Creating a new employee ({current_id}) for the same person causes "
                    f"duplicate enrollment.\n\n"
                    f"Click NO to switch back to Update Existing mode for {bio_id}.\n"
                    f"Click YES ONLY if a DIFFERENT physical person is being enrolled."
                )
                if not proceed_new:
                    self._apply_recognized_employee_suggestion(bio_id)
                    return None
            else:
                self._apply_recognized_employee_suggestion(bio_id)
                return None

        matches = self.db.find_matching_employees(name, department=department, position=position)
        exact_matches = [m for m in matches if m.get("exact_profile_match")]
        if exact_matches:
            existing = exact_matches[0]
            warn_msg = (
                f"Duplicate person detected: '{existing['name']}' is already registered as "
                f"{existing['employee_id']} ({existing.get('department') or '-'} / "
                f"{existing.get('position') or '-'}).\n\n"
                f"A person cannot be re-enrolled under a new ID. Update {existing['employee_id']} instead."
            )
            self.load_employee_for_update(existing["employee_id"])
            if show_popup:
                messagebox.showwarning("Duplicate Person Blocked", warn_msg)
            self.status_var.set(warn_msg)
            return None

        if matches and not allow_same_name:
            existing = matches[0]
            summary_list = "\n".join(
                f"- {m['employee_id']}: {m['name']} ({m.get('department') or '-'} / {m.get('position') or '-'})"
                for m in matches
            )
            if show_popup:
                confirmed_different = messagebox.askyesno(
                    "Possible Duplicate Person",
                    f"An employee with the same name already exists:\n{summary_list}\n\n"
                    f"If this is the SAME person, click NO to update {existing['employee_id']} instead.\n"
                    f"Click YES only if this is a DIFFERENT person who shares the same name."
                )
                if not confirmed_different:
                    self.load_employee_for_update(existing["employee_id"])
                    self.status_var.set(
                        f"Switched to existing employee {existing['employee_id']}. Update existing record instead."
                    )
                    return None
                allow_same_name = True
            else:
                self.load_employee_for_update(existing["employee_id"])
                self.status_var.set(
                    f"Blocked potential duplicate for '{name}'. Loaded {existing['employee_id']} for update."
                )
                return None

        try:
            record = self.db.register_employee(
                name=name,
                department=department,
                position=position,
                employee_id=current_id,
                face_db_dir=self.face_db_dir,
                allow_same_name=allow_same_name,
            )
        except DuplicatePersonError as exc:
            if exc.matches:
                self.load_employee_for_update(exc.matches[0]["employee_id"])
            if show_popup:
                messagebox.showwarning("Duplicate Person Blocked", str(exc))
            self.status_var.set(f"Blocked: {exc}")
            return None
        except (ValueError, sqlite3.IntegrityError) as exc:
            # Refresh ID in case another session inserted the same ID concurrently
            self.refresh_next_employee_id()
            if show_popup:
                messagebox.showerror("Duplicate / Validation Error", str(exc))
            self.status_var.set(f"Error: {exc}")
            return None

        self.last_registered_id = record["employee_id"]
        self.name_var.set("")
        self.department_var.set("")
        self.position_var.set("")
        next_id = self.refresh_next_employee_id()
        self.status_var.set(
            f"Saved {record['employee_id']} ({record['name']}). Face folder ready. Next ID: {next_id}"
        )

        if show_popup:
            messagebox.showinfo(
                "Success",
                f"Employee {record['employee_id']} registered successfully.\n"
                f"Face folder: {record['face_folder']}"
            )
        return record

    def launch_face_capture(self, employee_id):
        """Launch the face capture tool for the specified employee ID."""
        capture_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "capture_face.py")
        return subprocess.Popen(
            [sys.executable, capture_script, "--employee-id", employee_id],
            cwd=APP_DIR
        )

    def save_and_enroll(self):
        """Register or update the employee, ensure their face folder, and launch face capture."""
        record = self.save_employee(show_popup=True)
        if not record:
            return
        self.launch_face_capture(record["employee_id"])
        self.status_var.set(
            f"Face capture launched for {record['employee_id']}; click 'Train Face Model' after capturing."
        )

    def retrain_model(self):
        """Retrain the LBPH model from all enrolled face folders."""
        ok, info = train_face_model(dataset_path=self.face_db_dir)
        if ok:
            self.status_var.set(f"Model trained successfully for {len(info)} employee(s).")
            messagebox.showinfo("Training Complete", f"Face recognition model updated.\nEmployees: {info}")
        else:
            self.status_var.set(f"Training skipped: {info}")
            messagebox.showwarning("Training Notice", str(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Employee Registration & Face Enrollment")
    parser.add_argument("--recognized-id", default=None, help="Currently recognized existing employee ID")
    parser.add_argument("--no-probe", action="store_true", help="Disable startup webcam biometric probe")
    args = parser.parse_args()

    app = EmployeeRegistrationApp(
        recognized_id=args.recognized_id,
        enable_biometric_probe=not args.no_probe,
    )
    app.root.mainloop()
