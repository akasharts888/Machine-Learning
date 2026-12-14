"""
Problem 4 – Employee Management System
Print the names of all employees.
Find employees earning more than ₹40,000.
Find the employee with the highest salary.
Extract all employees belonging to the AI department.
Increase everyone's salary by 10%.
Add a new employee.
Delete an employee using their employee ID.
"""
employees = {
    "E101": {"name": "Rahul", "salary": 35000, "department": "AI"},
    "E102": {"name": "Priya", "salary": 45000, "department": "HR"},
    "E103": {"name": "Aman", "salary": 55000, "department": "AI"},
    "E104": {"name": "Neha", "salary": 30000, "department": "Engineering"}
}

print("names of all employees: ",[emp[1]["name"] for emp in employees.items()])


print("employees earning more than ₹40,000: ",[emp[0] for emp in employees.items() if emp[1]["salary"]>40000])
highest = -1
name = None
for emp in employees.items():
    if emp[1]["salary"]>highest:
        highest = emp[1]["salary"]
        name = emp[1]["name"]
print("employee with the highest salary: ",name)
print("all employees belonging to the AI department: ",[emp[0] for emp in employees.items() if emp[1]["department"]=="AI"])

for emp in employees.values():
    emp["salary"] *= 1.10

print("\n Increase everyone's salary by 10% : ",[emp[1]["salary"] for emp in employees.items()])
employees["E105"] = {"name": "Kunal", "salary": 25000, "department": "Engineering"}
print("New employee :",employees)

employees.pop("E103")
print("\n Employees Dict After deletion :",employees)

print("\n" + "-"*50 + "\n")

"""
Problem 5 – Word Frequency Counter
Create a dictionary that stores the frequency of each word..
Find the most frequently occurring word.
Find words appearing only once.
Create a dictionary containing only words with frequency greater than one.
"""
sentence = "python is easy and python is powerful and python is popular"

sentence_count = {word:0 for word in set(sentence.split())}
for i in sentence.split():
    sentence_count[i] += 1

print("Sentence count : ",sentence_count)

print("frequently occurring word :",[word for word in sentence_count if sentence_count[word] == max(sentence_count.values())])
print("words appearing only once :",[word for word, count in sentence_count.items() if count == 1])

print("dictionary containing only words with frequency greater than one :",{word:count for word,count in sentence_count.items() if count>1})

print("\n" + "-"*50 + "\n")

"""
Problem 6 – Dictionary Comprehensionr
A dictionary mapping each number to its square.
A dictionary mapping each number to whether it is even or odd.
A dictionary containing only even numbers and their cubes.
"""

numbers = [1, 2, 3, 4, 5, 6]

print("dictionary mapping each number to its square :",{num:num**2 for num in numbers})
print("dictionary mapping each number to whether it is even or odd :",{num:"even" if num % 2 == 0 else "odd" for num in numbers})
print("dictionary containing only even numbers and their cubes :",{num:num**3 for num in numbers if num % 2 == 0 })
