"""NCCL Multi-GPU Communication Benchmark

Tests allreduce, allgather, broadcast latency and bandwidth across GPUs.
"""

import torch
import torch.distributed as dist
from typing import Dict, List, Optional
import time
import os


class NCCLBenchmark:
    """Benchmark multi-GPU communication operations."""
    
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        
        self.world_size = torch.cuda.device_count()
        if self.world_size < 2:
            raise RuntimeError(f"Need at least 2 GPUs, found {self.world_size}")
        
        self.gpu_name = torch.cuda.get_device_name(0)
        
    def init_process_group(self):
        """Initialize distributed process group if not already initialized."""
        if not dist.is_initialized():
            # Use NCCL backend for GPU communication
            dist.init_process_group(
                backend='nccl',
                init_method='tcp://localhost:29500',
                world_size=self.world_size,
                rank=int(os.environ.get('RANK', 0))
            )
    
    def benchmark_allreduce(
        self,
        size_mb: int,
        num_iterations: int = 100,
        warmup_iterations: int = 10,
    ) -> Dict:
        """Benchmark allreduce operation."""
        
        size_bytes = size_mb * 1024 * 1024
        num_elements = size_bytes // 4  # float32
        
        device = torch.device(f'cuda:{dist.get_rank()}')
        tensor = torch.randn(num_elements, dtype=torch.float32, device=device)
        
        # Warmup
        for _ in range(warmup_iterations):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed_time_s = elapsed_time_ms / 1000.0
        
        # Calculate bandwidth
        # Allreduce: (world_size - 1) * 2 * data_size / world_size ≈ 2 * data_size
        bytes_transferred = size_bytes * 2 * num_iterations
        bandwidth_gb_s = (bytes_transferred / elapsed_time_s) / (1024**3)
        
        # Calculate algorithm bandwidth (accounts for collective pattern)
        algo_bandwidth = (size_bytes * num_iterations / elapsed_time_s) / (1024**3)
        
        return {
            "operation": "allreduce",
            "size_mb": size_mb,
            "bandwidth_gb_s": bandwidth_gb_s,
            "algo_bandwidth_gb_s": algo_bandwidth,
            "latency_us": (elapsed_time_ms * 1000) / num_iterations,
            "time_ms": elapsed_time_ms / num_iterations,
        }
    
    def benchmark_allgather(
        self,
        size_mb: int,
        num_iterations: int = 100,
        warmup_iterations: int = 10,
    ) -> Dict:
        """Benchmark allgather operation."""
        
        size_bytes = size_mb * 1024 * 1024
        num_elements = size_bytes // 4
        
        device = torch.device(f'cuda:{dist.get_rank()}')
        tensor = torch.randn(num_elements, dtype=torch.float32, device=device)
        output_tensors = [
            torch.empty_like(tensor) for _ in range(self.world_size)
        ]
        
        # Warmup
        for _ in range(warmup_iterations):
            dist.all_gather(output_tensors, tensor)
            torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            dist.all_gather(output_tensors, tensor)
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed_time_s = elapsed_time_ms / 1000.0
        
        # Calculate bandwidth
        bytes_transferred = size_bytes * (self.world_size - 1) * num_iterations
        bandwidth_gb_s = (bytes_transferred / elapsed_time_s) / (1024**3)
        
        return {
            "operation": "allgather",
            "size_mb": size_mb,
            "bandwidth_gb_s": bandwidth_gb_s,
            "latency_us": (elapsed_time_ms * 1000) / num_iterations,
            "time_ms": elapsed_time_ms / num_iterations,
        }
    
    def benchmark_broadcast(
        self,
        size_mb: int,
        num_iterations: int = 100,
        warmup_iterations: int = 10,
    ) -> Dict:
        """Benchmark broadcast operation."""
        
        size_bytes = size_mb * 1024 * 1024
        num_elements = size_bytes // 4
        
        device = torch.device(f'cuda:{dist.get_rank()}')
        tensor = torch.randn(num_elements, dtype=torch.float32, device=device)
        
        # Warmup
        for _ in range(warmup_iterations):
            dist.broadcast(tensor, src=0)
            torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            dist.broadcast(tensor, src=0)
        end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed_time_s = elapsed_time_ms / 1000.0
        
        # Calculate bandwidth
        bytes_transferred = size_bytes * num_iterations
        bandwidth_gb_s = (bytes_transferred / elapsed_time_s) / (1024**3)
        
        return {
            "operation": "broadcast",
            "size_mb": size_mb,
            "bandwidth_gb_s": bandwidth_gb_s,
            "latency_us": (elapsed_time_ms * 1000) / num_iterations,
            "time_ms": elapsed_time_ms / num_iterations,
        }
    
    def detect_interconnect(self) -> str:
        """Attempt to detect GPU interconnect type."""
        # Check for NVLink
        try:
            # NVLink detection is hardware-specific
            # This is a simplified check
            if "A100" in self.gpu_name or "H100" in self.gpu_name:
                return "NVLink (assumed)"
            elif "V100" in self.gpu_name:
                return "NVLink (NVLink2)"
            else:
                return "PCIe"
        except:
            return "Unknown"
    
    def run_benchmark_single_process(self, sizes_mb: List[int] = None) -> Dict:
        """Run NCCL benchmark in a single process (simplified, for testing)."""
        
        if sizes_mb is None:
            sizes_mb = [1, 10, 100, 500]
        
        results = {
            "gpu_name": self.gpu_name,
            "num_gpus": self.world_size,
            "interconnect": self.detect_interconnect(),
            "benchmarks": []
        }
        
        print(f"  GPUs: {self.world_size}")
        print(f"  Interconnect: {results['interconnect']}")
        
        # Note: Real NCCL benchmarks require multiple processes
        # This is a simplified version for demonstration
        print("\n  Note: Multi-process NCCL benchmarking requires torch.distributed.launch")
        print("  Run with: torchrun --nproc_per_node=<num_gpus> -m chamber_benchmark.nccl_bench")
        
        return results


def run_distributed_benchmark(sizes_mb: List[int] = None) -> Dict:
    """Run NCCL benchmark (should be called via torchrun)."""
    
    if not dist.is_available():
        raise RuntimeError("PyTorch distributed not available")
    
    # Initialize process group
    dist.init_process_group(backend='nccl')
    
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    if sizes_mb is None:
        sizes_mb = [1, 10, 100, 500]
    
    bench = NCCLBenchmark()
    
    results = {
        "gpu_name": torch.cuda.get_device_name(rank),
        "num_gpus": world_size,
        "interconnect": bench.detect_interconnect(),
        "benchmarks": []
    }
    
    if rank == 0:
        print(f"Running NCCL Benchmark...")
        print("=" * 60)
        print(f"  GPUs: {world_size}")
        print(f"  Interconnect: {results['interconnect']}")
    
    for size_mb in sizes_mb:
        if rank == 0:
            print(f"\n  Testing {size_mb} MB...")
        
        # Skip if too large
        gpu_mem_gb = torch.cuda.get_device_properties(rank).total_memory / (1024**3)
        if size_mb * world_size > gpu_mem_gb * 1024 * 0.8:
            if rank == 0:
                print(f"    Skipping (too large)")
            continue
        
        # Test each operation
        for op_func, op_name in [
            (bench.benchmark_allreduce, "allreduce"),
            (bench.benchmark_allgather, "allgather"),
            (bench.benchmark_broadcast, "broadcast"),
        ]:
            try:
                result = op_func(size_mb)
                if rank == 0:
                    results["benchmarks"].append(result)
                    print(f"    {op_name}: {result['bandwidth_gb_s']:.2f} GB/s "
                          f"({result['latency_us']:.2f} μs)")
            except Exception as e:
                if rank == 0:
                    print(f"    {op_name} failed: {e}")
    
    dist.destroy_process_group()
    
    return results if rank == 0 else None


def run(output_file: str = None) -> Dict:
    """Run NCCL benchmark (wrapper for single or multi-process)."""
    
    if dist.is_available() and 'RANK' in os.environ:
        # Running under torchrun
        results = run_distributed_benchmark()
        
        if results and output_file:
            import json
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to {output_file}")
        
        return results
    else:
        # Single process mode - just show info
        print("Running NCCL Benchmark...")
        print("=" * 60)
        
        bench = NCCLBenchmark()
        results = bench.run_benchmark_single_process()
        
        if output_file:
            import json
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
        
        return results


if __name__ == "__main__":
    run()
