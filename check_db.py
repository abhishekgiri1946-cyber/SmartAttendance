from database import get_db

db = get_db("attendance.db")

tables = db.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
).fetchall()

print("Database Tables:")
for table in tables:
    print(table[0])

students = db.execute(
    "SELECT id, name, roll_no FROM students"
).fetchall()

print("\nStudent Records:")
for student in students:
    print(tuple(student))

db.close()