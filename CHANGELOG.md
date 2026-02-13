# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-02-12

### Added
- Initial release of Chamber Benchmark Suite
- GEMM benchmark for matrix multiplication (FP32, FP16, BF16, FP8)
- Memory bandwidth benchmark (HBM read/write, L2 cache)
- NCCL multi-GPU communication benchmark (allreduce, allgather, broadcast)
- Training benchmark with ResNet-50 (FP32 and AMP)
- Storage benchmark for data loading performance
- Automatic report generation with baseline comparisons
- Command-line interface (`chamber-bench`)
- Support for A100, H100, V100 baseline comparisons
- Python API for programmatic usage
- Comprehensive test suite
- Documentation and examples

### Features
- Automatic hardware detection
- Performance classification (excellent/good/fair/poor)
- JSON output for all benchmarks
- Human-readable text reports
- Multi-GPU support (NCCL)
- Automatic Mixed Precision (AMP) support
- Storage type testing (local SSD, NFS, S3)
- Configurable batch sizes and matrix dimensions

### Known Issues
- NCCL benchmark requires torchrun for proper multi-process execution
- FP8 support requires H100 or newer GPUs
- S3 storage benchmarking requires additional configuration
