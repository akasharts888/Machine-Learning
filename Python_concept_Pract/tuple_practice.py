from collections import Counter
"""
Problem 9 – Employee Records
Extract each value using tuple unpacking.
Print the employee's name and designation.
Find the index of the salary.
Convert the tuple into a list.
Update the salary to ₹50,000 by converting it back into a tuple.
"""
import operator
employee = ("Akash", 23, "AI Engineer", 45000)
print("value using tuple unpacking: ",*employee)
print("the employee's name and designation :",(employee[0],employee[2]))
print("index of the salary :",employee.index(45000))
print("Convert the tuple into a list :",list(employee))
employee = list(employee)
employee[3] = 50000
employee = tuple(employee)
print("Update the salary to ₹50,000 by converting it back into a tuple :", employee)

print("\n" + "-"*50 + "\n")
"""
Problem 10 – Coordinate Processing
Extract all X coordinates.
Extract all Y coordinates.
Calculate the sum of all X and Y coordinates.
Find the coordinate with the highest X value.
Swap X and Y values in every tuple.
"""
coordinates = [(10, 20), (30, 40), (50, 60), (70, 80)]
x_cord = [x[0] for x in coordinates]
y_cord = [x[1] for x in coordinates]

print("all X coordinates :",x_cord)
print("all Y coordinates :",y_cord)
print("Sum of X:", sum(x_cord), "| Sum of Y:", sum(y_cord))
# print(x_cord.index())
print("coordinate with the highest X value :",coordinates[x_cord.index(max(x_cord))])
print("swapped list of tuple : ", [(y,x) for x,y in coordinates])
print("\n" + "-"*50 + "\n")


"""
Problem 11 – Calculator
Support addition, subtraction, multiplication and division.
Return the result.
Handle division by zero.
Handle invalid operations.
"""
def calculator(a, b, operation):
    ops = {
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": operator.truediv,
        "//": operator.floordiv,
        "%": operator.mod,
        "**": operator.pow,
        "&": operator.and_,
        "|": operator.or_,
        "^": operator.xor,
        "<<": operator.lshift,
        ">>": operator.rshift,
    }
    if operation not in ops:
        return "Error: Invalid operation"

    if operation in ("/", "%", "//") and b == 0:
        return "Error: Zero division is not allowed"

    return ops[operation](a, b)

print(calculator(10, 5, "+"))
print(calculator(10, 0, "/"))
print(calculator(10, 5, "$"))

print("\n" + "-"*50 + "\n")
"""
Problem 12 – Shopping Bill Generator
Accept any number of products and their prices.
Calculate the total bill.
Apply the given discount percentage.
Return the final bill.
Print a detailed bill.
"""
def generate_bill(customer_name,discount=0,**items,):
    total_bill = sum(items.values())
    disc_amount = total_bill * (discount / 100)
    final_bill = total_bill - disc_amount
    print(f"--- Bill for {customer_name} ---")
    for product, price in items.items():
        print(f"{product.capitalize():<15} : ₹{price:.2f}")
    print("-" * 28)
    print(f"{'Subtotal':<15} : ₹{total_bill:.2f}")
    print(f"Discount ({discount}%)  : -₹{disc_amount:.2f}")
    print(f"{'Final Bill':<15} : ₹{final_bill:.2f}")

generate_bill(
    "Akash",
    discount=10,
    shirt=500,
    jeans=300,
    cap=200
)

print("\n" + "-"*50 + "\n")
"""
Problem 13 – Employee Profile Generator
Accept arbitrary employee details.
Return a dictionary.
Print all employee information.
Handle missing optional details gracefully.
"""

def create_employee(name, **details):
    profile = {
        "name": name,
        "age": "Not Provided",
        "department": "Not Provided",
        "salary": "Not Provided",
    }

    for key, value in details.items():
        # Treat None, empty strings "", whitespace "  ", and empty lists [] as blank
        if value is not None and value != "" and value != []:
            profile[key] = value
        elif key not in profile:
            profile[key] = "Not Provided"
    print(f"---- Details of {name} ----")
    for field, value in profile.items():
        print(f"{field.capitalize()} : {value}")

    return profile
    

create_employee(
    "Akash",
    age=23,
    department="AI",
    salary=45000,
    skills=["Python", "ML", "LangChain"]
)
emp2 = create_employee("Rahul", department="HR")
emp = create_employee(
    "Neha",
    age=None,
    department="",
    salary="",
    skills=[],
    location=""
)
print("\n" + "-"*50 + "\n")
"""
Problem 14 – Scope Challenge
Predict the output without running the code.
Explain why each value is printed.
Modify the program using global.
Modify it using nonlocal.
"""

x = 100

def first():
    # global x
    x = 50

    def second():
        nonlocal x
        x = 20
        print(x)

    second()
    print(x)

first()
print(x)
print("\n" + "-"*50 + "\n")

"""
Problem 15 – Sorting Employee Records
Sort employees by salary using lambda.
Sort employees by name.
Extract employees earning more than ₹40,000 using filter().
Extract only salaries using map().
Calculate the average salary.
"""

employees = [
    {"name": "Rahul", "salary": 35000},
    {"name": "Priya", "salary": 50000},
    {"name": "Aman", "salary": 40000},
    {"name": "Neha", "salary": 60000}
]

print("Sorted employees by salary : ",sorted(employees, key=lambda emp: emp["salary"]))
print("\n Sorted employees by name : ",sorted(employees, key=lambda emp: emp["name"]))
def extract_emplyees(employee):
    return employee["salary"] > 40000
print("\n employees earning more than ₹40,000 : ",list(filter(extract_emplyees,employees)) )
salaries = list(map(lambda emp: emp["salary"], employees))
print("\n Extract only salaries using map() : ",salaries)
print("Averag salary :",sum(salaries) / len(salaries))

print("\n" + "-"*50 + "\n")
"""
Problem 16 –Lambda + Dictionary + List Comprehension
Sort products by price.
Extract products costing more than ₹1,000.
Apply a 10% discount using map() and lambda.
Create a dictionary mapping product names to discounted prices.
Find the most expensive product.
"""
products = [
    {"name": "Laptop", "price": 50000},
    {"name": "Mouse", "price": 500},
    {"name": "Keyboard", "price": 1500},
    {"name": "Monitor", "price": 12000}
]
print("Sort products by price : ",sorted(products, key=lambda prod: prod["price"]))
def extract_products(product):
    return product["price"] > 1000
print("\n products costing more than ₹1,000 : ",list(filter(extract_products,products)) )
discount_10 = list(map(lambda prod: prod["price"] - prod["price"]*0.10 , products))
print(f"A 10% discount using map() and lambda",discount_10)

print("dictionary mapping product names to discounted prices",{prod["name"]: price for prod, price in zip(products, discount_10)})
print("Most expensive product :", max(products, key=lambda prod: prod["price"]))
print("\n" + "-"*50 + "\n")

"""
Challenge 17 – Student Management System
Calculate each student's average.
Find the topper.
Identify students who passed (average >= 60).
Generate a dictionary of student names and averages.
Search for a student by ID.
Add and remove students.
"""

students = [
    {"id": 1, "name": "Rahul", "marks": [80, 75, 90]},
    {"id": 2, "name": "Priya", "marks": [90, 85, 95]},
    {"id": 3, "name": "Aman", "marks": [60, 65, 70]}
]

for stud in students:
    stud["avg"] = round(sum(stud["marks"]) / len(stud["marks"]),2)
    print(f"Average marks of {stud["name"]} is {stud["avg"]}")

print(f"Topper is {max([stud["avg"] for stud in students])}")

stud_avg = {stud["name"] : stud["avg"] for stud in students}
print(f"Students passesd : {[stud["name"] for key, value in stud_avg.items() if value>60]}")
print("dictionary : ",stud_avg)

print("Student : ",[stud for stud in students if stud['id'] == 1])
students.append({"id":4,"name":"Kirti","marks":[65,47,95]})
idx = next((i for i, stud in enumerate(students) if stud["id"] == 2), None)
print("Index of student with id 2:", idx)
students.pop(idx)


print("Final students after removing and adding new students :",students)

print("\n" + "-"*50 + "\n")
"""
Challenge 18 – Inventory Management System
Add new products.
Update product quantities.
Calculate total inventory value.
Find products with quantity below 10.
Find the most expensive product.
Generate a report using dictionary comprehension.
Accept product details through function arguments.
"""

inventory = {
    "Laptop": {"price": 50000, "quantity": 5},
    "Mouse": {"price": 500, "quantity": 20},
    "Keyboard": {"price": 1500, "quantity": 10}
}

inventory["Monitor"] = {"price":15000,"quantity":2}
inventory["Mouse"]["quantity"] = 25

print("Inventory after updation :",inventory)

print("total inventory value: ",sum([value["price"] for key,value in inventory.items()]))
print("products with quantity below 10: ",[key for key,value in inventory.items() if value['quantity']<10])
print("the most expensive product: ",max(inventory, key=lambda prod: inventory[prod]["price"]))

def add_product(inventory, name, price, quantity):
    inventory[name] = {"price": price, "quantity": quantity}

def generate_report(inventory):
    return {
        name: {
            "total_value": details["price"] * details["quantity"],
            "status": "In Stock" if details["quantity"] > 0 else "Out of Stock"
        }
        for name, details in inventory.items()
    }
add_product(inventory, "Processor", 12000, 8)
report = generate_report(inventory)
for product, info in report.items():
    print(f"\n {product}: Total Value = ₹{info['total_value']} ({info['status']})")
print("\n" + "-"*50 + "\n")
"""
Challenge 19 – API Data Processor
Find users who know Python.
Extract all unique skills.
Find skills common to all users.
Create a dictionary mapping each skill to the number of users who know it.
Sort skills by popularity.
Search users by name using a function.
"""

users = [
    {"id": 1, "name": "Rahul", "skills": ["Python", "ML"]},
    {"id": 2, "name": "Priya", "skills": ["Python", "SQL"]},
    {"id": 3, "name": "Aman", "skills": ["Java", "Python"]},
    {"id": 4, "name": "Neha", "skills": ["SQL", "Java"]}
]

print("Users who know Python : ",[user["name"] for user in users if "Python" in user["skills"]])
print("all unique skills :",set([skill for user in users for skill in user["skills"]]))
print("skills common to all users :",set.intersection(*(set(user["skills"]) for user in users)))

skill_counts = Counter(skill for user in users for skill in user["skills"])
print("dictionary mapping each skill to the number of users who know it :",skill_counts)
sorted_skills_with_counts = skill_counts.most_common()
sorted_skills = [skill for skill, _ in skill_counts.most_common()]
print("Skills by popularity (with counts):", sorted_skills_with_counts)
print("Skills by popularity:", sorted_skills)

def search_user(users_list, name):
    return next(
        (user for user in users_list if user["name"].lower() == name.lower()),
        "User not found"
    )

print("Search 'priya':", search_user(users, "priya"))
print("Search 'Karan':", search_user(users, "Karan"))
print("\n" + "-"*50 + "\n")


