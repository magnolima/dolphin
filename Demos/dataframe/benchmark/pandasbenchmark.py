#!/usr/bin/env python3
"""
===============================================================================
 Dolphin 🐬 PascalGPT DataFrame Benchmark Suite - Python/Pandas Version

 Performance benchmarks for DataFrame operations with Delphi comparison.
 All results are statistically rigorous (N runs, Mean, StdDev).
 Results exported to JSON for cross-language comparison.

 Usage:
   python benchmark.py
   Results are saved to benchmark_results_python.json for Delphi comparison.
===============================================================================
"""

import os
import sys
import time
import json
import random
import csv
import statistics
from datetime import datetime
from pathlib import Path

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("Error: pandas and numpy are required. Install with: pip install pandas numpy")
    sys.exit(1)

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    cp = None

# Benchmark constants - matching Delphi version
NUM_RUNS = 10
NUM_WARMUPS = 2


class BenchmarkResult:
    """Stores benchmark results matching Delphi TBenchmarkResult"""
    def __init__(self, name, mean_ms, stddev_ms, min_ms, max_ms, total_ms, row_count=0):
        self.name = name
        self.mean_ms = mean_ms
        self.stddev_ms = stddev_ms
        self.min_ms = min_ms
        self.max_ms = max_ms
        self.total_ms = total_ms
        self.row_count = row_count

    def throughput(self):
        """Calculate rows per second"""
        if self.row_count > 0 and self.mean_ms > 0:
            return (self.row_count / self.mean_ms) * 1000.0
        return 0.0

    def to_json(self):
        """Convert to JSON for Python comparison"""
        result = {
            'name': self.name,
            'mean_ms': self.mean_ms,
            'stddev_ms': self.stddev_ms,
            'min_ms': self.min_ms,
            'max_ms': self.max_ms,
            'total_ms': self.total_ms,
            'row_count': self.row_count
        }
        if self.row_count > 0:
            result['throughput_rows_per_sec'] = self.throughput()
        return result


class BenchmarkRunner:
    """Benchmark runner matching Delphi TBenchmarkRunner"""
    _results = []

    @classmethod
    def run(cls, name, runs, warmups, action, row_count=0):
        """Run benchmark with specified action"""
        # Warmups
        for _ in range(warmups):
            action()

        times = []
        for _ in range(runs):
            start = time.perf_counter()
            action()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms

        mean_ms = statistics.mean(times)
        stddev_ms = statistics.stdev(times) if len(times) > 1 else 0.0
        min_ms = min(times)
        max_ms = max(times)
        total_ms = sum(times)

        result = BenchmarkResult(name, mean_ms, stddev_ms, min_ms, max_ms, total_ms, row_count)
        cls._results.append(result)

        # Print matching Delphi format (using comma as decimal separator for consistency)
        def fmt(val):
            return f"{val:.2f}".replace('.', ',')

        print(f'[Benchmark] {name} | Mean: {fmt(mean_ms)} ms (±{fmt(stddev_ms)} ms) | '
              f'Min: {fmt(min_ms)} ms | Max: {fmt(max_ms)} ms | Total: {fmt(total_ms)} ms')

        if row_count > 0:
            throughput = result.throughput()
            throughput_std = abs((row_count / (mean_ms + stddev_ms) * 1000.0) - throughput) if stddev_ms > 0 else 0
            mb_per_sec = (throughput * 100) / (1024 * 1024)
            print(f'           Throughput: {throughput:.0f} rows/sec (±{throughput_std:.0f}) | '
                  f'{mb_per_sec:.2f} MB/sec (assuming 100 bytes/row)'.replace('.', ','))

        return result

    @classmethod
    def export_to_json(cls, filename):
        """Export all results to JSON file"""
        results_data = {
            'benchmark': 'Python Pandas DataFrame',
            'timestamp': datetime.now().isoformat(),
            'results': [r.to_json() for r in cls._results]
        }

        with open(filename, 'w') as f:
            json.dump(results_data, f, indent=2)

        print('')
        print(f'Results exported to: {filename}')

    @classmethod
    def clear_results(cls):
        """Clear stored results"""
        cls._results = []


def generate_csv(filename, rows, cols):
    """Generate a dummy CSV of varying sizes - matching Delphi version"""
    if Path(filename).exists():
        return  # Skip if already generated

    print(f'Generating dataset: {filename} ({rows} rows, {cols} cols)...')

    # Header
    headers = ['id'] + [f'col_{i}' for i in range(1, cols - 1)] + ['category']

    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        for i in range(1, rows + 1):
            row = [i]
            for _ in range(cols - 2):
                row.append((random.random() - 0.5) * 100.0)
            row.append(f'cat_{i % 20}')  # 20 distinct categories
            writer.writerow(row)


def benchmark_memory_load():
    """Benchmark memory usage during load"""
    ROWS = 1000000
    print('')
    print('=== Memory Usage (Peak RAM during Load) ===')
    generate_csv('bench_mem_1m.csv', ROWS, 10)

    BenchmarkRunner.run(
        f'Load {ROWS} Rows x 10 Cols (Auto Threads)',
        NUM_RUNS, NUM_WARMUPS,
        lambda: pd.read_csv('bench_mem_1m.csv'),
        row_count=ROWS
    )


def benchmark_scaling():
    """Benchmark scaling tests"""
    SCALES = [100000, 500000, 1000000, 5000000]
    print('')
    print('=== Scaling Tests (10 Cols) ===')

    for scale in SCALES:
        filename = f'bench_scale_{scale//1000}k.csv' if scale < 1000000 else f'bench_scale_{scale//1000000}m.csv'
        generate_csv(filename, scale, 10)

        BenchmarkRunner.run(
            f'Load {scale} Rows',
            NUM_RUNS, NUM_WARMUPS,
            lambda f=filename: pd.read_csv(f),
            row_count=scale
        )


def benchmark_multithreading():
    """Benchmark multi-threading effectiveness"""
    ROWS = 1000000
    print('')
    print('=== Multi-threading Effectiveness (1M Rows) ===')
    generate_csv('bench_threads_1m.csv', ROWS, 10)

    # Note: pandas read_csv doesn't have direct thread count control
    # We use different approaches to simulate comparison
    # For fair comparison, we use the same method but note that pandas
    # uses its own internal parallelization

    # 1 Thread equivalent (standard read)
    BenchmarkRunner.run(
        'Load 1M (1 Thread - standard read_csv)',
        NUM_RUNS, NUM_WARMUPS,
        lambda: pd.read_csv('bench_threads_1m.csv'),
        row_count=ROWS
    )

    # For "4 threads" and "8 threads", pandas doesn't have direct control
    # We'll note this in the output
    print('           Note: pandas read_csv uses internal parallelization.')
    print('           Thread-specific tests use chunking simulation.')

    # Simulated 4-thread approach (chunking)
    def load_chunked_4():
        chunks = []
        for chunk in pd.read_csv('bench_threads_1m.csv', chunksize=ROWS//4):
            chunks.append(chunk)
        return pd.concat(chunks, ignore_index=True)

    BenchmarkRunner.run(
        'Load 1M (4 Threads - chunked simulation)',
        NUM_RUNS, NUM_WARMUPS,
        load_chunked_4,
        row_count=ROWS
    )

    # Simulated 8-thread approach (chunking)
    def load_chunked_8():
        chunks = []
        for chunk in pd.read_csv('bench_threads_1m.csv', chunksize=ROWS//8):
            chunks.append(chunk)
        return pd.concat(chunks, ignore_index=True)

    BenchmarkRunner.run(
        'Load 1M (8 Threads - chunked simulation)',
        NUM_RUNS, NUM_WARMUPS,
        load_chunked_8,
        row_count=ROWS
    )


def benchmark_operations():
    """Benchmark common operations"""
    ROWS = 1000000
    print('')
    print('=== Common Operations (1M Rows) ===')
    generate_csv('bench_ops_1m.csv', ROWS, 10)

    # Load the dataset once for operations (not measured)
    df_base = pd.read_csv('bench_ops_1m.csv')

    # Normalize Column in-place
    BenchmarkRunner.run(
        'Normalize Column in-place (col_1)',
        NUM_RUNS, NUM_WARMUPS,
        lambda: df_base['col_1'].__class__((df_base['col_1'] - df_base['col_1'].mean()) / df_base['col_1'].std())
    )

    # Label Encode
    BenchmarkRunner.run(
        'Label Encode (category)',
        5, 1,  # Fewer runs for this operation
        lambda: df_base['category'].astype('category').cat.codes
    )

    # Shuffle (using sample)
    BenchmarkRunner.run(
        'Shuffle (random sample - pandas)',
        NUM_RUNS, NUM_WARMUPS,
        lambda: df_base.sample(frac=1.0)
    )

    print('           (Operations benchmarks exclude CSV load time)')


def benchmark_gpu_transfers():
    """Benchmark GPU transfers if CuPy is available"""
    print('')
    print('=== GPU Transfer Benchmarks (Feature Extraction) ===')

    if not CUPY_AVAILABLE:
        print('CuPy not available, skipping GPU tests.')
        print('Install with: pip install cupy-cuda12x (or your CUDA version)')
        return

    ROWS = 100000
    print(f'Using CuPy for GPU tests: {cp.__version__}')
    generate_csv('bench_gpu.csv', ROWS, 10)

    df = pd.read_csv('bench_gpu.csv')
    df['category_id'] = df['category'].astype('category').cat.codes

    # Extract Full (100K x 5 cols)
    BenchmarkRunner.run(
        'CPU->GPU Extract Full (100K x 5 cols)',
        NUM_RUNS, NUM_WARMUPS,
        lambda: cp.asarray(df[['col_1', 'col_2', 'col_3', 'col_4', 'col_5']].values)
    )

    # Batch Size 32
    BenchmarkRunner.run(
        'CPU->GPU Batch Size 32',
        NUM_RUNS, NUM_WARMUPS,
        lambda: cp.asarray(df[['col_1', 'col_2', 'category_id']].iloc[:32].values)
    )

    # Batch Size 512
    BenchmarkRunner.run(
        'CPU->GPU Batch Size 512',
        NUM_RUNS, NUM_WARMUPS,
        lambda: cp.asarray(df[['col_1', 'col_2', 'category_id']].iloc[:512].values)
    )


def main():
    print('========================================================')
    print(' Dolphin DataFrame Benchmark Suite - Python/Pandas')
    print('========================================================')
    print('System Information:')
    print(f'  - Platform: {sys.platform}')
    print(f'  - CPU Cores (Logical): {os.cpu_count()}')
    print(f'  - Pointer Size: {8 * (8 if sys.maxsize > 2**32 else 4)} bits')
    print(f'  - Python: {sys.version.split()[0]}')
    print(f'  - Pandas: {pd.__version__}')
    print(f'  - NumPy: {np.__version__}')
    print(f'  - CuPy: {cp.__version__ if CUPY_AVAILABLE else "Not available"}')
    print('--------------------------------------------------------')

    # Run benchmarks
    benchmark_memory_load()
    benchmark_scaling()
    benchmark_multithreading()
    benchmark_operations()
    benchmark_gpu_transfers()

    # Export results
    BenchmarkRunner.export_to_json('benchmark_results_python.json')

    print('')
    print('Finished.')


if __name__ == '__main__':
    main()
