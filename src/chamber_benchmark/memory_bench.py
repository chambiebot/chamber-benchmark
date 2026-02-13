"""GPU Memory Bandwidth Benchmark

Tests HBM read/write bandwidth and L2 cache performance.
"""

import torch
import time
from typing import Dict, List
import numpy as np


class MemoryBenchmark:
    """Benchmark GPU memory bandwidth."""
    
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        
        self.gpu_name = torch.cuda.get_device_name(0)
        self.gpu_properties = torch.cuda.get_device_properties(0)
        
    def get_theoretical_bandwidth_gb_s(self) -> float:
        """Get theoretical peak memory bandwidth in GB/s."""
        # Common GPU memory bandwidths
        bandwidth_specs = {
            "A100": 1555,  # HBM2e
            "A100-80GB": 2039,  # HBM2e
            "H100": 3352,  # HBM3
            "V100": 900,   # HBM2
            "A10": 600,    # GDDR6
        }
        
        for key, bandwidth in bandwidth_specs.items():
            if key in self.gpu_name:
                return bandwidth
        
        return 0.0  # Unknown
    
    def benchmark_copy(
        self,
        size_mb: int,
        num_iterations: int = 100,
        warmup_iterations: int = 10,
    ) -> Dict[str, float]:
        """Benchmark simple memory copy (read + write)."""
        
        size_bytes = size_mb * 1024 * 1024
        num_elements = size_bytes // 4  # float32
        
        # Create tensors
        src = torch.randn(num_elements, dtype=torch.float32, device=self.device)
        dst = torch.empty_like(src)
        
        # Warmup
        for _ in range(warmup_iterations):
            dst.copy_(src)
            torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            dst.copy_(src)
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed_time_s = elapsed_time_ms / 1000.0
        
        # Calculate bandwidth (copy involves read + write)
        bytes_transferred = size_bytes * num_iterations * 2  # read + write
        bandwidth_gb_s = (bytes_transferred / elapsed_time_s) / (1024**3)
        
        theoretical_bw = self.get_theoretical_bandwidth_gb_s()
        efficiency = (bandwidth_gb_s / theoretical_bw * 100) if theoretical_bw > 0 else 0.0
        
        return {
            "operation": "copy",
            "size_mb": size_mb,
            "bandwidth_gb_s": bandwidth_gb_s,
            "theoretical_bandwidth_gb_s": theoretical_bw,
            "efficiency_percent": efficiency,
            "time_ms": elapsed_time_ms / num_iterations,
        }
    
    def benchmark_read(
        self,
        size_mb: int,
        num_iterations: int = 100,
        warmup_iterations: int = 10,
    ) -> Dict[str, float]:
        """Benchmark memory read bandwidth using sum reduction."""
        
        size_bytes = size_mb * 1024 * 1024
        num_elements = size_bytes // 4  # float32
        
        # Create tensor
        src = torch.randn(num_elements, dtype=torch.float32, device=self.device)
        
        # Warmup
        for _ in range(warmup_iterations):
            _ = src.sum()
            torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            _ = src.sum()
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed_time_s = elapsed_time_ms / 1000.0
        
        # Calculate bandwidth (read only)
        bytes_read = size_bytes * num_iterations
        bandwidth_gb_s = (bytes_read / elapsed_time_s) / (1024**3)
        
        theoretical_bw = self.get_theoretical_bandwidth_gb_s()
        efficiency = (bandwidth_gb_s / theoretical_bw * 100) if theoretical_bw > 0 else 0.0
        
        return {
            "operation": "read",
            "size_mb": size_mb,
            "bandwidth_gb_s": bandwidth_gb_s,
            "theoretical_bandwidth_gb_s": theoretical_bw,
            "efficiency_percent": efficiency,
            "time_ms": elapsed_time_ms / num_iterations,
        }
    
    def benchmark_write(
        self,
        size_mb: int,
        num_iterations: int = 100,
        warmup_iterations: int = 10,
    ) -> Dict[str, float]:
        """Benchmark memory write bandwidth."""
        
        size_bytes = size_mb * 1024 * 1024
        num_elements = size_bytes // 4  # float32
        
        # Create tensor
        dst = torch.empty(num_elements, dtype=torch.float32, device=self.device)
        value = 3.14
        
        # Warmup
        for _ in range(warmup_iterations):
            dst.fill_(value)
            torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            dst.fill_(value)
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed_time_s = elapsed_time_ms / 1000.0
        
        # Calculate bandwidth (write only)
        bytes_written = size_bytes * num_iterations
        bandwidth_gb_s = (bytes_written / elapsed_time_s) / (1024**3)
        
        theoretical_bw = self.get_theoretical_bandwidth_gb_s()
        efficiency = (bandwidth_gb_s / theoretical_bw * 100) if theoretical_bw > 0 else 0.0
        
        return {
            "operation": "write",
            "size_mb": size_mb,
            "bandwidth_gb_s": bandwidth_gb_s,
            "theoretical_bandwidth_gb_s": theoretical_bw,
            "efficiency_percent": efficiency,
            "time_ms": elapsed_time_ms / num_iterations,
        }
    
    def benchmark_l2_cache(self) -> Dict[str, float]:
        """Benchmark L2 cache performance with small repeated accesses."""
        
        # L2 cache size is typically 40-50MB on modern GPUs
        # Use a small array that fits in cache
        size_mb = 10
        size_bytes = size_mb * 1024 * 1024
        num_elements = size_bytes // 4
        
        src = torch.randn(num_elements, dtype=torch.float32, device=self.device)
        
        num_iterations = 1000
        warmup_iterations = 100
        
        # Warmup - load into cache
        for _ in range(warmup_iterations):
            _ = src.sum()
            torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            _ = src.sum()
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed_time_s = elapsed_time_ms / 1000.0
        
        # Calculate bandwidth
        bytes_read = size_bytes * num_iterations
        bandwidth_gb_s = (bytes_read / elapsed_time_s) / (1024**3)
        
        return {
            "operation": "l2_cache",
            "size_mb": size_mb,
            "bandwidth_gb_s": bandwidth_gb_s,
            "time_ms": elapsed_time_ms / num_iterations,
        }
    
    def run_benchmark(self, sizes_mb: List[int] = None) -> Dict:
        """Run full memory bandwidth benchmark suite."""
        if sizes_mb is None:
            # Test various sizes from cache-friendly to HBM
            sizes_mb = [1, 10, 100, 500, 1000]
        
        results = {
            "gpu_name": self.gpu_name,
            "gpu_memory_gb": self.gpu_properties.total_memory / (1024**3),
            "theoretical_bandwidth_gb_s": self.get_theoretical_bandwidth_gb_s(),
            "benchmarks": []
        }
        
        # L2 cache test
        print("  Testing L2 cache...")
        try:
            cache_result = self.benchmark_l2_cache()
            results["benchmarks"].append(cache_result)
            print(f"    L2 Cache: {cache_result['bandwidth_gb_s']:.2f} GB/s")
        except Exception as e:
            print(f"    L2 cache test failed: {e}")
        
        # Test different sizes
        for size_mb in sizes_mb:
            print(f"  Testing {size_mb} MB...")
            
            # Skip if size is too large for GPU memory
            if size_mb * 3 > results["gpu_memory_gb"] * 1024:
                print(f"    Skipping (too large for GPU memory)")
                continue
            
            for op_func, op_name in [
                (self.benchmark_read, "read"),
                (self.benchmark_write, "write"),
                (self.benchmark_copy, "copy"),
            ]:
                try:
                    result = op_func(size_mb)
                    results["benchmarks"].append(result)
                    print(f"    {op_name}: {result['bandwidth_gb_s']:.2f} GB/s "
                          f"({result['efficiency_percent']:.1f}% efficiency)")
                except Exception as e:
                    print(f"    {op_name} failed: {e}")
        
        return results


def run(output_file: str = None) -> Dict:
    """Run memory bandwidth benchmark and optionally save results."""
    print("Running Memory Bandwidth Benchmark...")
    print("=" * 60)
    
    bench = MemoryBenchmark()
    results = bench.run_benchmark()
    
    if output_file:
        import json
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_file}")
    
    return results
