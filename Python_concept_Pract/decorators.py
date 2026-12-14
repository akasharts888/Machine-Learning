"""
Problem 1 — Execution Timer
Create a decorator called execution_timer.

Requirements:
- It should measure how long a function takes to execute.
- Print the execution time after the function completes.
- It should work with any function.
"""

import time
import random
from functools import wraps

# def execution_timer(func):
#     def myinner(a,b):
#         start = time.perf_counter()
#         func(a,b)
#         end = time.perf_counter()
#         return f"Execution time: {end - start:.6f} seconds"
#     return myinner

def execution_timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()

        try:
            result = func(*args, **kwargs)
            return result
        finally:
            end = time.perf_counter()
            print(f"Execution time: {end - start:.6f} seconds")

    return wrapper

@execution_timer
def add(a,b):
   return a+b
@execution_timer
def sub(a,b):
    return a-b
@execution_timer
def truediv(a,b):
    return a/b


print(add(2000,40000000000))
print(sub(2000,40000000000))
print(truediv(2000,40000000000))
print("\n" + "-"*50 + "\n")

"""
Problem 2 — Function Call Logger
Create a decorator called log_function_call.

Requirements:
- Print the function name whenever it is called.
- Print the positional and keyword arguments passed to it.
- Return the original function's result.
- It should support different functions and argument combinations.
"""

# def log_function_call(func):
#     def myinner(a,b,c=2):
#         result = func(a,b,c)
#         return f"Function name is {func.__name__} amd possitional and key arguments are {a,b,c} and the resul is {result}"
#     return myinner
def log_function_call(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print(f"Function: {func.__name__}")
        print(f"Positional arguments: {args}")
        print(f"Keyword arguments: {kwargs}")

        return func(*args, **kwargs)

    return wrapper

@log_function_call
def add(a,b,c=300):
   return a+b

print(add(2000,40000000000))
print(add(2000,40000000000,c = 4000))

print("\n" + "-"*50 + "\n")


"""
Problem 3 — Retry Mechanism
Imagine you're calling an external API that occasionally fails.

Create a decorator called retry.

Requirements:
- Accept a parameter max_retries.
- Retry the decorated function if it raises an exception.
- Stop after the maximum number of attempts.
- Return the result if successful.
- If all attempts fail, raise the last exception.
"""

def retry(max_retries):
    def decorator(func):
        def wrapper(currency):
            last_error = None
            for attempt in range(max_retries):
                try:
                    return func(currency)
                except Exception as exc:
                    last_error = exc
            raise last_error
        return wrapper
    return decorator


@retry(max_retries=10)
def fetch_rate(currency):
    number = random.random()
    if number < 0.7:  # Simulates transient API failure
        print(f"Got this random numebr : {number}")
        raise ConnectionError("External rate API timed out")
    print(f"Got this random numebr : {number}")
    return f"1 USD -> {currency} (ok)"


print(fetch_rate("INR"))


print("\n" + "-"*50 + "\n")

"""
Problem 4 — Authentication Check
Imagine you have an application with protected functions.

Create a decorator called require_auth.

Requirements:
- Accept a function.
- Check whether the user is authenticated before executing it.
- If authenticated, execute the function.
- Otherwise, print "Authentication required" and don't execute it.
You can simulate authentication using a global variable for now.
"""

is_authenticated = False  # Simulated global auth state

def require_auth(func):
    def wrapper(*args, **kwargs):
        if not is_authenticated:
            print("Authentication required")
            return None
        return func(*args, **kwargs)
    return wrapper

@require_auth
def view_dashboard():
    print("Welcome to your dashboard!")
    return "Dashboard data"



view_dashboard()
# Output: Authentication required

# 2. Logged in -> allowed to run
is_authenticated = True
result = view_dashboard()
print("Returned:", result)

print("\n" + "-"*50 + "\n")

print("\n" + "-"*50 + "Context Manager "+ "-"*50 + "\n")
"""
Problem 5 — Custom File Manager
Create a context manager class called FileManager.

Requirements:
- Accept a file path and mode.
- Open the file when entering the with block.
- Close the file when exiting the block.
- Support reading and writing.
"""


class FileManager:
    def __init__(self,file_path,mode):
        self.file_path = file_path
        self.mode = mode
        self.file = None

    def __enter__(self):
        print("Entered")
        self.file = open(self.file_path, self.mode, encoding="utf-8")
        return self.file

    def __exit__(self, exc_type, exc, tb):
        if self.file:
            self.file.close()
        print("Exited!")
        return False  # Do not suppress exceptions


# Writing example
with FileManager(r"E:\Study\Python_concept_Pract\text_file.txt", "w") as f:
    f.write("Hello from FileManager!\n")

# Reading example
with FileManager(r"E:\Study\Python_concept_Pract\text_file.txt", "r") as f:
    content = f.read()
    print(content)

print("\n" + "-"*50 + "\n")

"""
Problem 6 — Execution Context Logger
Create a context manager called ExecutionLogger.

Requirements:
- Print "Execution started" when entering the context.
- Print "Execution completed" when leaving the context.
- Print "Execution failed" if an exception occurs.
- Do not suppress exceptions.
"""

class ExecutionLogger:
    def __enter__(self):
        print("Execution started")
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            print("Execution failed")
        else:
            print("Execution completed")
        return False

# Successful execution
with ExecutionLogger():
    print("Running task...")

# Failing execution (exception still propagates)
try:
    with ExecutionLogger():
        print("Running risky task...")
        raise ValueError("Something went wrong")
except Exception as e:
    print(f"Caught outside: {e}")


print("\n" + "-"*50 + "\n")

"""
Problem 7 — Temporary Configuration Override
Imagine your application has a configuration:

Create a context manager that temporarily changes configuration values.

Requirements:
- Accept configuration updates.
- Apply them when entering the with block.
- Restore the original configuration when exiting, even if an exception occurs.
"""

config = {
    "model": "llama-3",
    "temperature": 0.7,
    "max_tokens": 1000
}

class TemporaryConfig:
    def __init__(self,config,temperature,max_tokens):
        self.config = config
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._previous = {}
    
    def __enter__(self):
        self._previous = {
            "temperature": self.config.get("temperature"),
            "max_tokens": self.config.get("max_tokens"),
            "had_temperature": "temperature" in self.config,
            "had_max_tokens": "max_tokens" in self.config,
        }
        self.config["temperature"] = self.temperature
        self.config["max_tokens"] = self.max_tokens
        return self.config

    def __exit__(self, exc_type, exc, tb):
        if self._previous.get("had_temperature"):
            self.config["temperature"] = self._previous["temperature"]
        elif "temperature" in self.config:
            del self.config["temperature"]

        if self._previous.get("had_max_tokens"):
            self.config["max_tokens"] = self._previous["max_tokens"]
        elif "max_tokens" in self.config:
            del self.config["max_tokens"]

        if exc_type is not None:
            print("Execution failed")
        else:
            print("Execution completed")
        return False

with TemporaryConfig(config, temperature=0.2, max_tokens=500):
    print("Inside block:", config)

print("After block:", config)
print("\n" + "-"*50 + "\n")