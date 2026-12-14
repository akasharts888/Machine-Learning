"""
Problem 7 – Course Enrollment System
Students enrolled in both courses.
Students enrolled only in Python.
Students enrolled only in Java.
All unique students enrolled in either course.
Students enrolled in exactly one course.
"""
python_students = {"Rahul", "Aman", "Priya", "Neha", "Karan"}
java_students = {"Aman", "Priya", "Rohit", "Karan"}

print("Students enrolled in both courses :",python_students & java_students)
print("Students enrolled only in Python :",python_students - java_students)
print("Students enrolled only in Java :", java_students - python_students )
print("All unique students enrolled in either course :",python_students | java_students)
print("Students enrolled in exactly one course :",python_students ^ java_students)
print("\n" + "-"*50 + "\n")
"""
Problem 8 – Duplicate Detection
Identify duplicate IDs.
Generate a list of unique IDs.
Find the total number of unique users.
Check whether user ID 105 exists.
"""
user_ids = [101, 102, 103, 101, 104, 102, 105, 103, 106]

print("Identify duplicate IDs :",{uid for uid in user_ids if user_ids.count(uid) > 1})
print("list of unique IDs :",list(set(user_ids)))
print("total number of unique users :",len(list(set(user_ids))))
print("whether user ID 105 exists :",105 in user_ids)

print("\n" + "-"*50 + "\n")
