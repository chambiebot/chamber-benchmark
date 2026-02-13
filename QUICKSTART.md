# Chamber Benchmark - Quick Start Guide

## Installation

```bash
cd chamber-benchmark
pip install -e .
```

## Run Your First Benchmark

```bash
# Show system information
chamber-bench info

# Run all benchmarks (saves to ./results/)
chamber-bench run --all

# View results
cat results/benchmark_report.txt
```

## Common Commands

```bash
# Run specific benchmarks
chamber-bench run --gpu          # GEMM/compute only
chamber-bench run --memory       # Memory bandwidth only
chamber-bench run --training     # ResNet-50 training

# Run multiple
chamber-bench run --gpu --memory --training

# Custom output directory
chamber-bench run --all --output ./my-results

# Generate report from existing results
chamber-bench report --results-dir ./results
```

## Python API Quick Example

```python
import torch
from chamber_benchmark import gemm_bench

# Create benchmark
bench = gemm_bench.GEMMBenchmark()

# Run single test
result = bench.benchmark_matmul(
    m=4096, n=4096, k=4096,
    dtype=torch.float16
)

print(f"FP16 Performance: {result['tflops']:.2f} TFLOPS")
print(f"Efficiency: {result['efficiency_percent']:.1f}%")
```

## Expected Results

### NVIDIA A100
- **GEMM FP16**: ~300 TFLOPS (95%+ efficiency)
- **Memory**: ~1,500 GB/s (95%+ efficiency)
- **ResNet-50 AMP**: ~2,500 images/sec @ batch=128

### NVIDIA H100
- **GEMM FP16**: ~950 TFLOPS (95%+ efficiency)
- **Memory**: ~3,200 GB/s (95%+ efficiency)
- **ResNet-50 AMP**: ~5,000 images/sec @ batch=128

## Troubleshooting

### CUDA Out of Memory
```bash
# Use smaller batch sizes
chamber-bench run --training  # Will auto-detect and skip large batches
```

### Multi-GPU NCCL Testing
```bash
# For proper multi-GPU testing, use torchrun:
torchrun --nproc_per_node=4 -m chamber_benchmark.nccl_bench
```

### No GPU Detected
```bash
# Verify CUDA installation
python -c "import torch; print(torch.cuda.is_available())"
nvidia-smi
```

## What Each Benchmark Tests

| Benchmark | Tests | Output Metric |
|-----------|-------|---------------|
| **GEMM** | Matrix multiplication (FP32/FP16/BF16/FP8) | TFLOPS, Efficiency % |
| **Memory** | HBM bandwidth, L2 cache | GB/s, Efficiency % |
| **NCCL** | Multi-GPU communication (allreduce, etc.) | GB/s, Latency μs |
| **Training** | ResNet-50 training throughput | Images/sec |
| **Storage** | Data loading from disk | MB/s, IOPS |

## Output Files

After running `chamber-bench run --all`:

```
results/
├── gemm_results.json          # Raw GEMM data
├── memory_results.json        # Raw memory data
├── training_results.json      # Raw training data
├── storage_results.json       # Raw storage data
└── benchmark_report.txt       # Human-readable summary
```

## Performance Status Guide

- 🟢 **Excellent** (≥95%): GPU performing at peak
- 🟡 **Good** (≥85%): Normal performance
- 🟠 **Fair** (≥70%): Below expectations, check thermals
- 🔴 **Poor** (<70%): Issues detected, investigate

## Need Help?

- **Full Documentation**: See `README.md`
- **Examples**: Check `examples/basic_usage.py`
- **Issues**: https://github.com/chamber/chamber-benchmark/issues

## One-Liner Test

```bash
# Quick smoke test
python -c "from chamber_benchmark import gemm_bench; import torch; print(f'TFLOPS: {gemm_bench.GEMMBenchmark().benchmark_matmul(1024,1024,1024,torch.float32)[\"tflops\"]:.2f}')"
```

---

**Ready to benchmark!** 🚀

Run `chamber-bench run --all` to get started.
