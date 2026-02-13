"""Matrix Multiplication (GEMM) Benchmark

Measures actual TFLOPS vs theoretical for different precision types.
"""

import torch
import time
from typing import Dict, List, Tuple
import numpy as np


class GEMMBenchmark:
    """Benchmark matrix multiplication performance across different precisions."""
    
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        
        # Get GPU properties
        self.gpu_name = torch.cuda.get_device_name(0)
        self.gpu_properties = torch.cuda.get_device_properties(0)
        
    def get_theoretical_tflops(self, dtype: torch.dtype) -> float:
        """Get theoretical peak TFLOPS for the GPU and dtype."""
        # These are approximate values for common GPUs
        # A100: FP32=19.5, FP16/BF16=312, TF32=156
        # H100: FP32=67, FP16/BF16=989, FP8=1979
        gpu_specs = {
            "A100": {"fp32": 19.5, "fp16": 312, "bf16": 312, "fp8": 624},
            "H100": {"fp32": 67, "fp16": 989, "bf16": 989, "fp8": 1979},
            "V100": {"fp32": 15.7, "fp16": 125, "bf16": 0, "fp8": 0},
            "A10": {"fp32": 31.2, "fp16": 125, "bf16": 125, "fp8": 0},
        }
        
        # Detect GPU type
        gpu_type = None
        for key in gpu_specs.keys():
            if key in self.gpu_name:
                gpu_type = key
                break
        
        if gpu_type is None:
            return 0.0  # Unknown GPU
        
        dtype_map = {
            torch.float32: "fp32",
            torch.float16: "fp16",
            torch.bfloat16: "bf16",
        }
        
        dtype_key = dtype_map.get(dtype, "fp32")
        return gpu_specs[gpu_type].get(dtype_key, 0.0)
    
    def benchmark_matmul(
        self,
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        num_iterations: int = 100,
        warmup_iterations: int = 10,
    ) -> Dict[str, float]:
        """Benchmark matrix multiplication C = A @ B where A is (m, k) and B is (k, n)."""
        
        # Create random matrices
        torch.cuda.synchronize()
        A = torch.randn(m, k, dtype=dtype, device=self.device)
        B = torch.randn(k, n, dtype=dtype, device=self.device)
        
        # Warmup
        for _ in range(warmup_iterations):
            C = torch.matmul(A, B)
            torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            C = torch.matmul(A, B)
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed_time_s = elapsed_time_ms / 1000.0
        
        # Calculate FLOPS
        # For matrix multiplication: 2*m*n*k operations (multiply-add)
        flops_per_matmul = 2 * m * n * k
        total_flops = flops_per_matmul * num_iterations
        tflops = (total_flops / elapsed_time_s) / 1e12
        
        # Get theoretical peak
        theoretical_tflops = self.get_theoretical_tflops(dtype)
        efficiency = (tflops / theoretical_tflops * 100) if theoretical_tflops > 0 else 0.0
        
        return {
            "dtype": str(dtype),
            "matrix_size": f"{m}x{k} @ {k}x{n}",
            "tflops": tflops,
            "theoretical_tflops": theoretical_tflops,
            "efficiency_percent": efficiency,
            "time_ms": elapsed_time_ms / num_iterations,
        }
    
    def run_benchmark(self, matrix_sizes: List[Tuple[int, int, int]] = None) -> Dict:
        """Run full GEMM benchmark suite."""
        if matrix_sizes is None:
            # Common sizes: small, medium, large
            matrix_sizes = [
                (1024, 1024, 1024),
                (4096, 4096, 4096),
                (8192, 8192, 8192),
            ]
        
        dtypes = [torch.float32, torch.float16]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        
        results = {
            "gpu_name": self.gpu_name,
            "gpu_memory_gb": self.gpu_properties.total_memory / (1024**3),
            "benchmarks": []
        }
        
        for dtype in dtypes:
            for m, n, k in matrix_sizes:
                try:
                    result = self.benchmark_matmul(m, n, k, dtype)
                    results["benchmarks"].append(result)
                    print(f"  {result['dtype']} {result['matrix_size']}: "
                          f"{result['tflops']:.2f} TFLOPS "
                          f"({result['efficiency_percent']:.1f}% efficiency)")
                except Exception as e:
                    print(f"  Failed {dtype} {m}x{n}x{k}: {e}")
        
        return results


def run(output_file: str = None) -> Dict:
    """Run GEMM benchmark and optionally save results."""
    print("Running GEMM Benchmark...")
    print("=" * 60)
    
    bench = GEMMBenchmark()
    results = bench.run_benchmark()
    
    if output_file:
        import json
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_file}")
    
    return results
