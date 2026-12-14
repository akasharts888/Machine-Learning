"""
Problem 1 — Custom Iterator
Build a class called NumberIterator.

Requirements:
- Accept start and end in its constructor.
- Return numbers one at a time, starting from start.
- Stop when it reaches end.
- Make it work with a for loop.
"""

class NumberIterator:
    def __init__(self,start,end):
        self.start = start
        self.end = end
        self.current = start

    def __iter__(self):
        return self

    def __next__(self):
        if self.current < self.end:
            value = self.current
            self.current += 1
            return value
        raise StopIteration

numbers = NumberIterator(5,20)

for number in numbers:
    print(number)

print("\n" + "-"*50 + "\n")

"""
Problem 2 — Fibonacci Generator
Create a generator function called fibonacci(n).

Requirements:
- Generate the first n Fibonacci numbers.
- Use yield, not return for individual values.
- Avoid storing the entire sequence in a list.
"""

def fibonacci(n):
    a,b = 0,1
    i = 0
    while i<=n-1:
        yield a
        a,b = b,a+b
        i += 1

for i in fibonacci(7):
    print(i)

print("\n" + "-"*50 + "\n")


"""
Problem 3 — Log File Generator
Imagine you're processing a large application log file.

Create a generator function that:
- Accepts a file path.
- Reads the file line by line.
- Yields only lines containing "ERROR".
- Does not load the entire file into memory.
"""

def read_file(file_path):
    # r = open(file_path)

    # lines = r.readlines()

    # for line in lines:
    #     if "ERROR" in line:
    #         yield line
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            if "ERROR" in line:
                yield line

for line in read_file(r"E:\Study\Python_concept_Pract\text_file.txt"):
    print(line)


print("\n" + "-"*50 + "\n")

"""
Problem 4 — Data Processing Pipeline
Build a small data pipeline using generators.

Create three generator functions:
1. filter_even() - yields only even numbers.
2. filter_greater_than_30() - yields numbers greater than 30.
3. square_numbers() - yields the square of each number.
Connect them without converting intermediate results into lists.
"""

def filter_even(numbers):
    for num in numbers:
        if num % 2 == 0:
            yield num
def filter_greater_than_30(numbers):
    for num in numbers:
            if num > 30:
                yield num
def square_numbers(numbers):
    for num in numbers:
        yield num**2


numbers = [12, 45, 67, 23, 89, 34, 90, 11, 56]

# even_numbers = [num for num in filter_even(numbers)]
# greater_than_30 = [num for num in filter_greater_than_30(even_numbers)]
# squared_numbers = [num for num in square_numbers(greater_than_30)]
result = square_numbers(
    filter_greater_than_30(
        filter_even(numbers)
    )
)
print(list(result))
print("\n" + "-"*50 + "\n")