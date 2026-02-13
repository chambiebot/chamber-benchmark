# Chamber Benchmark Examples

This directory contains usage examples for the Chamber Benchmark Suite.

## Files

### basic_usage.py

Demonstrates basic usage of individual benchmark modules:
- Running GEMM benchmarks
- Memory bandwidth testing
- Training benchmarks
- Custom configurations

Run with:
```bash
python examples/basic_usage.py
```

## Quick Examples

### Using the CLI

```bash
# Run all benchmarks
chamber-bench run --all

# Run specific benchmarks
chamber-bench run --gpu --memory

# Generate report
chamber-bench report --results-dir ./results
```

### Using Python API

```python
from chamber_benchmark import gemm_bench

# Create benchmark instance
bench = gemm_bench.GEMMBenchmark()

# Run single test
result = bench.benchmark_matmul(4096, 4096, 4096, torch.float16)
print(f"Achieved {result['tflops']:.2f} TFLOPS")

# Run full suite
results = bench.run_benchmark()
```

### Custom Matrix Sizes

```python
from chamber_benchmark.gemm_bench import GEMMBenchmark
import torch

bench = GEMMBenchmark()

# Test custom sizes
custom_sizes = [
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (8192, 8192, 8192),
]

results = bench.run_benchmark(matrix_sizes=custom_sizes)
```

### Custom Training Batch Sizes

```python
from chamber_benchmark.training_bench import TrainingBenchmark

bench = TrainingBenchmark()

# Test specific batch sizes
batch_sizes = [16, 32, 64, 128, 256]
results = bench.run_benchmark(batch_sizes=batch_sizes)
```

### Multi-GPU NCCL Benchmark

```bash
# Run with torchrun for proper multi-GPU testing
torchrun --nproc_per_node=4 -m chamber_benchmark.nccl_bench
```

### Storage Benchmarks

```python
from chamber_benchmark import storage_bench

# Test multiple storage locations
storage_paths = {
    "local_ssd": "/tmp",
    "nfs": "/mnt/nfs",
    "fast_ssd": "/mnt/nvme",
}

results = storage_bench.run(storage_paths=storage_paths)
```

## Output

All benchmarks save results as JSON files and can generate human-readable reports:

- `gemm_results.json` - Matrix multiplication results
- `memory_results.json` - Memory bandwidth results
- `training_results.json` - Training throughput results
- `benchmark_report.txt` - Summary report with comparisons

## Tips

1. **Warm Start**: Benchmarks include warmup iterations to stabilize GPU clocks
2. **Memory Management**: Clear CUDA cache between tests: `torch.cuda.empty_cache()`
3. **Reproducibility**: Set random seeds for consistent results
4. **Batch Sizes**: Start with small batch sizes if GPU memory is limited
5. **Multi-GPU**: Ensure proper NCCL setup for communication benchmarks
