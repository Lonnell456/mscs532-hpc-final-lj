import time
import random
import numpy as np


def generate_matrix_list(n):
    """Generate an n x n matrix as a list of lists (baseline data structure)."""
    return [[random.random() for _ in range(n)] for _ in range(n)]


def generate_matrix_numpy(n):
    """Generate an n x n matrix as a NumPy array (optimized data structure)."""
    return np.random.rand(n, n)


def matmul_python(a, b):
    """Naive Python matrix multiplication using lists and nested loops."""
    n = len(a)
    # initialize result matrix with zeros
    result = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(n):
                s += a[i][k] * b[k][j]
            result[i][j] = s
    return result


def matmul_numpy(a, b):
    """Matrix multiplication using NumPy (vectorized, cache- and BLAS-aware)."""
    return a @ b  # same as np.matmul(a, b) or np.dot(a, b)


def time_function(fn, *args):
    """Utility to time how long a function call takes."""
    start = time.perf_counter()
    result = fn(*args)
    end = time.perf_counter()
    return result, end - start


def main():
    # You can adjust this size if your machine is slow or very fast.
    n = 300
    print(f"Matrix size: {n} x {n}\n")

    print("Generating baseline (list-of-lists) matrices...")
    a_list = generate_matrix_list(n)
    b_list = generate_matrix_list(n)

    print("Generating optimized (NumPy) matrices...")
    a_np = np.array(a_list)  # reuse same data to keep inputs comparable
    b_np = np.array(b_list)

    # Baseline timing
    print("\nRunning baseline Python implementation (nested loops)...")
    _, t_python = time_function(matmul_python, a_list, b_list)
    print(f"Baseline Python time: {t_python:.4f} seconds")

    # Optimized timing
    print("\nRunning optimized NumPy implementation...")
    _, t_numpy = time_function(matmul_numpy, a_np, b_np)
    print(f"Optimized NumPy time: {t_numpy:.4f} seconds")

    # Speedup
    if t_numpy > 0:
        speedup = t_python / t_numpy
        print(f"\nSpeedup (Python / NumPy): {speedup:.2f}x faster")
    else:
        print("\nNumPy time too small to compute a meaningful speedup.")

    print("\nDone.")


if __name__ == "__main__":
    main()
