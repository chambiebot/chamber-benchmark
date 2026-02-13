# Chamber Benchmark

A comprehensive GPU benchmarking suite for Chamber customers. Measure and validate GPU performance across compute, memory, communication, training, and storage workloads.

## Features

- **GEMM Benchmark**: Matrix multiplication performance across FP32, FP16, BF16, and FP8 precisions
- **Memory Benchmark**: GPU memory bandwidth testing (HBM read/write, L2 cache)
- **NCCL Benchmark**: Multi-GPU communication performance (allreduce, allgather, broadcast)
- **Training Benchmark**: Standardized ResNet-50 training throughput
- **Storage Benchmark**: Data loading performance from local SSD, NFS, and S3
- **Performance Reports**: Automatic comparison against known baselines (A100, H100, V100)

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd chamber-benchmark

# Install dependencies
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

### Requirements

- Python 3.8+
- PyTorch 2.0+ with CUDA support
- NVIDIA GPU with CUDA drivers
- (Optional) torchvision for ResNet-50 models
- (Optional) Multiple GPUs for NCCL benchmarks

## Quick Start

### Run All Benchmarks

```bash
chamber-bench run --all
```

Results will be saved to `./results/` directory.

### Run Specific Benchmarks

```bash
# GPU/GEMM only
chamber-bench run --gpu

# Memory bandwidth only
chamber-bench run --memory

# Training benchmark only
chamber-bench run --training

# Multiple benchmarks
chamber-bench run --gpu --memory --training

# Custom output directory
chamber-bench run --all --output ./my-results
```

### Generate Report

```bash
# Generate report from results
chamber-bench report --results-dir ./results

# Save report to file
chamber-bench report --results-dir ./results --output report.txt
```

### System Information

```bash
chamber-bench info
```

## Benchmark Details

### GEMM Benchmark

Tests matrix multiplication performance across different precisions:

- **FP32**: Standard single-precision floating point
- **FP16**: Half-precision (requires GPU support)
- **BF16**: Bfloat16 (requires GPU support)
- **FP8**: 8-bit floating point (H100+)

Measures:
- Actual TFLOPS achieved
- Comparison to theoretical peak
- Efficiency percentage

### Memory Benchmark

Tests GPU memory subsystem performance:

- **Sequential Read**: Large contiguous memory reads
- **Sequential Write**: Large contiguous memory writes
- **Random Read**: Random access patterns (IOPS)
- **Copy**: Read + Write operations
- **L2 Cache**: Small repeated accesses

Measures:
- Bandwidth in GB/s
- Efficiency vs theoretical peak
- IOPS for random access

### NCCL Benchmark

Tests multi-GPU communication (requires 2+ GPUs):

- **AllReduce**: Sum reduction across all GPUs
- **AllGather**: Gather data from all GPUs
- **Broadcast**: Broadcast from root to all GPUs

Run with `torchrun` for proper multi-process testing:

```bash
torchrun --nproc_per_node=<num_gpus> -m chamber_benchmark.nccl_bench
```

Measures:
- Bandwidth in GB/s
- Latency in microseconds
- Algorithm bandwidth

### Training Benchmark

Standardized ResNet-50 training benchmark:

- **FP32 Training**: Standard precision training
- **AMP Training**: Automatic Mixed Precision (FP16)
- **Inference**: Forward pass only

Tests multiple batch sizes (32, 64, 128, 256) to find optimal throughput.

Measures:
- Images per second
- Time per batch (ms)
- Comparison to expected performance

### Storage Benchmark

Tests data loading performance:

- **Sequential Read**: Large file sequential reading
- **Random Read**: Random file access patterns
- **DataLoader**: PyTorch DataLoader with multiple workers

Supports testing multiple storage types:
- Local SSD
- NFS mounts
- S3 (with appropriate configuration)

Measures:
- Throughput in MB/s
- IOPS for random access
- Samples per second for DataLoader

## Expected Performance (Baselines)

### NVIDIA A100 (40GB)

- **GEMM**: 19.5 TFLOPS (FP32), 312 TFLOPS (FP16/BF16)
- **Memory**: 1,555 GB/s
- **Training**: ~800 imgs/s (FP32), ~2500 imgs/s (AMP) @ batch_size=128

### NVIDIA H100

- **GEMM**: 67 TFLOPS (FP32), 989 TFLOPS (FP16/BF16), 1979 TFLOPS (FP8)
- **Memory**: 3,352 GB/s
- **Training**: ~1500 imgs/s (FP32), ~5000 imgs/s (AMP) @ batch_size=128

### NVIDIA V100

- **GEMM**: 15.7 TFLOPS (FP32), 125 TFLOPS (FP16)
- **Memory**: 900 GB/s
- **Training**: ~400 imgs/s (FP32), ~1200 imgs/s (AMP) @ batch_size=128

## Performance Status

Reports classify results into performance tiers:

- **Excellent**: ≥95% of expected performance
- **Good**: ≥85% of expected performance
- **Fair**: ≥70% of expected performance
- **Poor**: <70% of expected performance

## Output Files

All benchmarks save JSON results:

- `gemm_results.json` - GEMM benchmark results
- `memory_results.json` - Memory bandwidth results
- `nccl_results.json` - NCCL communication results (if multi-GPU)
- `training_results.json` - Training benchmark results
- `storage_results.json` - Storage benchmark results
- `benchmark_report.txt` - Human-readable summary report

## Python API

Use benchmarks programmatically:

```python
from chamber_benchmark import gemm_bench, memory_bench, training_bench

# Run GEMM benchmark
gemm_results = gemm_bench.run(output_file="gemm.json")

# Run memory benchmark
memory_results = memory_bench.run(output_file="memory.json")

# Run training benchmark
training_results = training_bench.run(output_file="training.json")

# Custom configurations
from chamber_benchmark.gemm_bench import GEMMBenchmark

bench = GEMMBenchmark()
result = bench.benchmark_matmul(4096, 4096, 4096, torch.float16)
print(f"Achieved {result['tflops']:.2f} TFLOPS")
```

## Development

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Run specific test
pytest tests/test_benchmarks.py::TestGEMMBenchmark -v
```

## Troubleshooting

### CUDA Out of Memory

Reduce batch sizes or matrix sizes:

```python
from chamber_benchmark.training_bench import TrainingBenchmark

bench = TrainingBenchmark()
results = bench.run_benchmark(batch_sizes=[16, 32, 64])
```

### Multiple GPU Detection

Ensure CUDA sees all GPUs:

```bash
nvidia-smi
chamber-bench info
```

### NCCL Benchmark Issues

NCCL benchmarks require proper distributed setup. For testing:

```bash
torchrun --nproc_per_node=2 -m chamber_benchmark.nccl_bench
```

## Contributing

Contributions welcome! Areas for improvement:

- Additional benchmark types (LLM inference, diffusion models)
- More GPU baselines (A10, L40, etc.)
- Cloud-specific optimizations (AWS, GCP, Azure)
- Enhanced reporting and visualization

## License

MIT License - See LICENSE file for details

## Support

For issues and questions:
- GitHub Issues: <repository-url>/issues
- Documentation: <documentation-url>
- Email: support@chamber.ai
