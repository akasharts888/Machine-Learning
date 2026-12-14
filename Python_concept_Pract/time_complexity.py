import time
import tracemalloc

def profile_call(func, *args, **kwargs):
    """Run func(*args, **kwargs) and return (result, elapsed_seconds, peak_memory_bytes)."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.clear_traces()

    start = time.perf_counter()
    try:
        result = func(*args, **kwargs)
    finally:
        elapsed = time.perf_counter() - start
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

    return result, elapsed, peak_bytes

"""
Problem 1 — Find Duplicate Elements
Given a list of integers, return all duplicate elements.

Requirements:
- Don't return duplicate values more than once.
- Preserve the order in which duplicates are first detected.
- Implement two solutions:
  1. Using nested loops.
  2. Using sets
"""
numbers = [1, 2, 3, 4, 2, 5, 3, 6, 1]

# Implementation using nested Loop
def duplicate_numbers(numbers:list[int],method:str):
    duplicates: list[int] = []
    mode = method.strip().lower()
    start_time = time.perf_counter()

    if method == "Nested Loop":
        for i in range(len(numbers)):
            for j in range(i + 1, len(numbers)):
                if numbers[i] == numbers[j] and numbers[i] not in duplicates:
                    duplicates.append(numbers[i])
        elapsed = round(time.perf_counter() - start_time, 6)
        return duplicates, elapsed
    
    if mode == "set":
        seen: set[int] = set()
        duplicates: list[int] = []
        for num in numbers:
            if num in seen:
                if num not in duplicates:
                    duplicates.append(num)
            else:
                seen.add(num)
        elapsed = round(time.perf_counter() - start_time, 6)
        return duplicates, elapsed


print(duplicate_numbers(numbers,"Nested Loop"))
print(duplicate_numbers(numbers,"Set"))
print("\n" + "-"*50 + "\n")

"""
Problem 2 — Two Sum
Given an array of integers and a target, return the indices of two numbers whose sum equals the targe
Requirements:
- Each element can be used only once.
- Assume exactly one valid answer exists.
- Implement:
  1. Brute-force solution.
  2. Optimised solution using a dictionary.
"""

def two_sum(numbers: list[int], target: int, mode: str) -> tuple[int, int, float, int]:
    normalized_mode = mode.strip().lower()
    tracemalloc.start()
    start_time = time.perf_counter()

    if normalized_mode == "brute-force":
        for i in range(len(numbers)):
            for j in range(i + 1, len(numbers)):
                if numbers[i] + numbers[j] == target:
                    elapsed = time.perf_counter() - start_time
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    return i, j, elapsed, peak_bytes
    elif normalized_mode == "optimized":
        seen: dict[int, int] = {}
        for idx, num in enumerate(numbers):
            complement = target - num
            if complement in seen:
                elapsed = time.perf_counter() - start_time
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                return seen[complement], idx, elapsed, peak_bytes
            seen[num] = idx
        

    else:
        tracemalloc.stop()
        raise ValueError(f"Unsupported mode '{mode}'. Use 'Brute-force' or 'optimized'.")

    tracemalloc.stop()
    raise ValueError("No two sum solution found.")

numbers = [2, 7, 11, 15]
target = 9

for m in ["Brute-force","optimized"]:
    idx1, idx2, elapsed_sec, peak_mem = two_sum(numbers, target, m)
    print(f"Mode: {m}")
    print(f"Indices: {idx1} and {idx2}")
    print(f"Time Used: {elapsed_sec:.6f} seconds")
    print(f"Peak Traced Memory: {peak_mem} bytes")
    print("-" * 50)


# sizes = [100, 1_000, 5_000, 20_000]

# print(
#     f"{'Size (n)':<10} | {'Brute Time (s)':<16} | {'Dict Time (s)':<15} | "
#     f"{'Brute Mem (KB)':<14} | {'Dict Mem (KB)'}"
# )
# print("-" * 72)

# for n in sizes:
#     # Answer is at the very end: (n - 2) and (n - 1)
#     arr = list(range(n))
#     target = arr[-2] + arr[-1]

#     _, _, t_brute, mem_brute = two_sum(arr, target, mode="brute-force")
#     _, _, t_dict, mem_dict = two_sum(arr, target, mode="optimized")

#     print(
#         f"{n:<10} | {t_brute:<16.6f} | {t_dict:<15.6f} | "
#         f"{mem_brute / 1024:<14.1f} | {mem_dict / 1024:.1f}"
#     )
print("\n" + "-"*50 + "\n")

"""
Problem 3 — Find the Missing Number
You are given an array containing distinct numbers from 0 to n, with exactly one number missing.
Requirements:
- Implement using sorting.
- Implement using a mathematical formula.
- Implement using a set.
"""

def missing_number(numbers: list[int],mode: str):
    normalized_mode = mode.strip().lower()
    n = len(numbers)

    if normalized_mode == "sorting":
        # sorted_list = sorted(numbers)

        # first = sorted_list[0]
        # i = 1
        # while True:
        #     first += 1
        #     if sorted_list[i] != first:
        #         return first
        #     i += 1
        for expected, num in enumerate(sorted(numbers)):
            if num != expected:
                return expected
        
        return n

    elif normalized_mode == "maths":
        # min_val = min(numbers)
        # max_val = max(numbers)

        # while min_val <= max_val:
        #     min_val += 1
        #     if min_val not in numbers:
        #         return min_val
        expected_sum = n * (n + 1) // 2
        return expected_sum - sum(numbers)

    elif normalized_mode == "set":
        # min_val = min(numbers)
        # max_val = max(numbers)

        # set_nums = set(range(min_val,max_val))
        # actual = set(numbers)
        # return (set_nums - actual).pop()
        expected_set = set(range(n + 1))
        return (expected_set - set(numbers)).pop()

    else:
        tracemalloc.stop()
        raise ValueError(f"Unsupported mode '{mode}'. Use 'Brute-force' or 'optimized'.")
    
    tracemalloc.stop()
    raise ValueError("No two sum solution found.")

# numbers = [1, 2, 4, 5, 6]
numbers = [3, 0, 1]

for m in ["sorting","maths","set"]:
# for m in ["sorting","maths","set"]:
    out, sec, mem_bytes = profile_call(missing_number,numbers, mode=m)
    print(f"Mode: {m}")
    print(f"output: {out}")
    print(f"Time Used: {sec:.6f} seconds")
    print(f"Peak Traced Memory: {mem_bytes} bytes")
    print("-" * 50)

print("\n" + "-"*50 + "\n")

"""
Problem 4 — First Non-Repeating Character
Given a string, find the first character that appears only once.

Requirements:
- Preserve the original character order.
- Return None if every character repeats.
- Try solving it using a dictionary.
"""

def non_repeating(text):
    seen: dict[str, int] = dict.fromkeys(text, 0)

    for i in text:
        seen[i] += 1
        print(f"value = {seen[i]} and key = {i}")

    print(seen)
    for key,value in seen.items():
        if value == 1:
            return key

    return None
        

text = "aabbcdeeff"
out, sec, mem_bytes = profile_call(non_repeating,text)
print(f"Mode: {m}")
print(f"output: {out}")
print(f"Time Used: {sec:.6f} seconds")
print(f"Peak Traced Memory: {mem_bytes} bytes")

print("\n" + "-"*50 + "\n")

"""
Problem 5 — Optimise a Data Processing Function
(Engineering challenge)

The goal is to return only active users.



Your tasks:
1. Analyse the existing implementation.
2. Optimise it using a set.
3. Compare the time and space complexity.
4. Explain when the optimised approach becomes particularly useful for large datasets.

"""
"Here's an intentionally inefficient implementat"
def get_active_users(users, active_user_ids,mode:str):
    normalized_mode = mode.strip().lower()
    if normalized_mode  == 'brut':

        active_users = []

        for user in users:
            for user_id in active_user_ids:
                if user["id"] == user_id:
                    active_users.append(user)
        return active_users

    elif normalized_mode == 'set':
        active_ids = set(active_user_ids)
        return [user for user in users if user["id"] in active_ids]

    else:
        raise ValueError(f"Unsupported mode '{mode}'. Use 'brut' or 'set'.")
users = [
    {"id": 1, "name": "Akash"},
    {"id": 2, "name": "Rahul"},
    {"id": 3, "name": "Neha"},
    {"id": 4, "name": "Priya"}
]

active_user_ids = [2, 4]

for mode in ["brut", "set"]:
    out, sec, mem_bytes = profile_call(get_active_users, users, active_user_ids, mode=mode)
    print(f"Mode: {mode}")
    print(f"Output: {out}")
    print(f"Time Used: {sec:.6f} seconds")
    print(f"Peak Traced Memory: {mem_bytes} bytes")
    print("-" * 50)
print("\n" + "-"*50 + "\n")
