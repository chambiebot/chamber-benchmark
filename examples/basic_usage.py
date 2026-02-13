"""Basic usage examples for Chamber Benchmark Suite"""

import torch
from chamber_benchmark import gemm_bench, memory_bench, training_bench


def example_gemm_benchmark():
    """Example: Run GEMM benchmark"""
    print("Running GEMM Benchmark...")
    
    bench = gemm_bench.GEMMBenchmark()
    
    # Test a specific matrix size and precision
    result = bench.benchmark_matmul(
        m=4096,
        n=4096,
        k=4096,
        dtype=torch.float16,
        num_iterations=100
    )
    
    print(f"FP16 GEMM Performance:")
    print(f"  Achieved: {result['tflops']:.2f} TFLOPS")
    print(f"  Theoretical: {result['theoretical_tflops']:.2f} TFLOPS")
    print(f"  Efficiency: {result['efficiency_percent']:.1f}%")
    
    # Run full benchmark suite
    results = bench.run_benchmark()
    print(f"\nTested {len(results['benchmarks'])} configurations")


def example_memory_benchmark():
    """Example: Run memory bandwidth benchmark"""
    print("\nRunning Memory Benchmark...")
    
    bench = memory_bench.MemoryBenchmark()
    
    # Test specific memory size
    result = bench.benchmark_copy(size_mb=100)
    
    print(f"Memory Copy (100 MB):")
    print(f"  Bandwidth: {result['bandwidth_gb_s']:.2f} GB/s")
    print(f"  Efficiency: {result['efficiency_percent']:.1f}%")


def example_training_benchmark():
    """Example: Run training benchmark"""
    print("\nRunning Training Benchmark...")
    
    bench = training_bench.TrainingBenchmark()
    
    # Test specific batch size
    result = bench.benchmark_training(
        batch_size=128,
        use_amp=True,  # Use Automatic Mixed Precision
        num_iterations=50
    )
    
    print(f"ResNet-50 Training (batch_size=128, AMP):")
    print(f"  Throughput: {result['images_per_second']:.2f} images/sec")
    print(f"  Time per batch: {result['time_per_batch_ms']:.2f} ms")


def example_custom_configuration():
    """Example: Custom benchmark configuration"""
    print("\nCustom Configuration Example...")
    
    bench = gemm_bench.GEMMBenchmark()
    
    # Test multiple matrix sizes
    sizes = [
        (2048, 2048, 2048),
        (4096, 4096, 4096),
        (8192, 8192, 8192),
    ]
    
    for m, n, k in sizes:
        result = bench.benchmark_matmul(m, n, k, torch.float16)
        print(f"  {m}x{n}x{k}: {result['tflops']:.2f} TFLOPS")


if __name__ == "__main__":
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("Error: CUDA is not available")
        exit(1)
    
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 60)
    
    # Run examples
    example_gemm_benchmark()
    example_memory_benchmark()
    example_training_benchmark()
    example_custom_configuration()
    
    print("\n" + "=" * 60)
    print("Examples completed!")
