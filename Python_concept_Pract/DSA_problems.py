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
Problem 1 — Move Zeroes
Easy
Given an integer array, move all zeroes to the end while maintaining the relative order of non-zero elements..

Requirements:
1. Maintain the relative order of non-zero elements.
2. Modify the original list rather than creating a new result list.
3. Minimise the number of operations.
Try solving it in two ways:
- Approach 1: Using an additional list (for comparison).
- Approach 2: In-place using two pointers.
"""

def move_zeros(numbers,mode:str):
    normalized_mode = mode.strip().lower()
    if normalized_mode == 'list':
        pass

    elif normalized_mode == 'pointers':
        pass

    return numbers

numbers = [0, 1, 0, 3, 12]

for mode in ["list", "pointers"]:
    out, sec, mem_bytes = profile_call(move_zeros, numbers,mode=mode)
    print(f"Mode: {mode}")
    print(f"Output: {out}")
    print(f"Time Used: {sec:.6f} seconds")
    print(f"Peak Traced Memory: {mem_bytes} bytes")
    print("-" * 50)
print("\n" + "-"*50 + "\n")