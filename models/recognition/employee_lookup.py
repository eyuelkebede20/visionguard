import os
import sys

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from database.db_manager import DatabaseManager


def main():
    employee_id = input("Employee ID: ")

    db = DatabaseManager()
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM employees WHERE employee_id=?",
            (employee_id,),
        )
        employee = cursor.fetchone()

    if employee:
        print("\nEmployee Found")
        print("ID:", employee[0])
        print("Name:", employee[1])
        print("Department:", employee[2])
        print("Position:", employee[3])
    else:
        print("Employee Not Found")


if __name__ == "__main__":
    main()
