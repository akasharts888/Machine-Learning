"""
Problem 1 – Student Performance Analyzer
Write a program to:
1. Find the highest and lowest marks.
2. Calculate the average marks.
3. Create a new list containing students who scored above 60.
4. Sort the marks in descending order.
5. Find the second-highest unique mark.
6. Create a list containing only passing marks (>= 40).
"""

marks = [78, 45, 89, 32, 90, 67, 55, 92, 40]
print("Highest and Lowest marks:", max(marks), min(marks))
print("Average marks:", sum(marks) / len(marks))
above_60 = [mark for mark in marks if mark > 60]
print("Students who scored above 60:", above_60)
sorted_marks = sorted(marks, reverse=True)
print("Marks sorted in descending order:", sorted_marks)
unique_marks = sorted(set(marks), reverse=True)
print("Second-highest unique mark:", (
    unique_marks[1] if len(unique_marks) >= 2 else None
))

print("Passing marks (>= 40):", [mark for mark in marks if mark >= 40])


print("\n" + "-"*50 + "\n")
"""Problem 2 – E-commerce Cart
Remove duplicate products.
Add "Headphones" to the cart.
Remove "Keyboard".
Count how many times each product appears.
Create a new list containing products whose names have more than five characters.
"""

cart = ["Laptop", "Mouse", "Keyboard", "Mouse", "Monitor", "Laptop"]

removed_duplicates = list(set(cart))
print("Cart after removing duplicates:", removed_duplicates)

cart.append("Headphones")
print("Cart after adding Headphones:", cart)

cart.remove("Keyboard")
print("Cart after removing Keyboard:", cart)

for product in set(cart):
    print(f"{product}: {cart.count(product)}")


long_name_products = [product for product in cart if len(product) > 5]
print("Products with names having more than five characters:", long_name_products)


print("\n" + "-"*50 + "\n")

"""Problem 3 – List Comprehension Challenge
Generate squares of all even numbers.
Extract numbers divisible by both 2 and 3.
Convert negative numbers to positive numbers:
"""

values = [-10, 20, -30, 40, -50]

print("Squares of all even numbers:", [x**2 for x in values if x % 2 == 0])
print("Numbers divisible by both 2 and 3 :", [x for x in values if x % 6 == 0])
print("Negative numbers converted to positive:", [abs(x) for x in values])
