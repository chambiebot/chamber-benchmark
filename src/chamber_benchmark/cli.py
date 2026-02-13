"""Command Line Interface for Chamber Benchmark Suite"""

import argparse
import sys
import os
from typing import Optional

from . import gemm_bench, memory_bench, nccl_bench, training_bench, storage_bench, report


def run_all_benchmarks(output_dir: str = "."):
    """Run all available benchmarks."""
    import torch
    
    print("\n" + "=" * 80)
    print("CHAMBER BENCHMARK SUITE")
    print("=" * 80)
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    
    print("=" * 80)
    print("")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Run GEMM benchmark
    print("\n[1/5] Running GEMM Benchmark...")
    print("-" * 80)
    try:
        gemm_bench.run(os.path.join(output_dir, "gemm_results.json"))
    except Exception as e:
        print(f"GEMM benchmark failed: {e}")
    
    # Run Memory benchmark
    print("\n[2/5] Running Memory Benchmark...")
    print("-" * 80)
    try:
        memory_bench.run(os.path.join(output_dir, "memory_results.json"))
    except Exception as e:
        print(f"Memory benchmark failed: {e}")
    
    # Run NCCL benchmark (only if multiple GPUs)
    if torch.cuda.device_count() > 1:
        print("\n[3/5] Running NCCL Benchmark...")
        print("-" * 80)
        try:
            nccl_bench.run(os.path.join(output_dir, "nccl_results.json"))
        except Exception as e:
            print(f"NCCL benchmark failed: {e}")
    else:
        print("\n[3/5] Skipping NCCL Benchmark (requires multiple GPUs)")
    
    # Run Training benchmark
    print("\n[4/5] Running Training Benchmark...")
    print("-" * 80)
    try:
        training_bench.run(os.path.join(output_dir, "training_results.json"))
    except Exception as e:
        print(f"Training benchmark failed: {e}")
    
    # Run Storage benchmark
    print("\n[5/5] Running Storage Benchmark...")
    print("-" * 80)
    try:
        storage_bench.run(os.path.join(output_dir, "storage_results.json"))
    except Exception as e:
        print(f"Storage benchmark failed: {e}")
    
    # Generate report
    print("\n" + "=" * 80)
    print("Generating Report...")
    print("=" * 80)
    try:
        report.generate_report(output_dir, os.path.join(output_dir, "benchmark_report.txt"))
    except Exception as e:
        print(f"Report generation failed: {e}")
    
    print("\n" + "=" * 80)
    print("Benchmark Complete!")
    print(f"Results saved to: {output_dir}")
    print("=" * 80)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Chamber Benchmark - GPU Benchmarking Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all benchmarks
  chamber-bench run --all
  
  # Run specific benchmarks
  chamber-bench run --gpu --memory
  
  # Run NCCL benchmark (requires multiple GPUs)
  chamber-bench run --nccl
  
  # Run training benchmark only
  chamber-bench run --training
  
  # Generate report from existing results
  chamber-bench report --results-dir ./results
  
  # Run with custom output directory
  chamber-bench run --all --output ./my-results
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Run command
    run_parser = subparsers.add_parser('run', help='Run benchmarks')
    run_parser.add_argument('--all', action='store_true', help='Run all benchmarks')
    run_parser.add_argument('--gpu', action='store_true', help='Run GPU/GEMM benchmark')
    run_parser.add_argument('--memory', action='store_true', help='Run memory bandwidth benchmark')
    run_parser.add_argument('--nccl', action='store_true', help='Run NCCL multi-GPU benchmark')
    run_parser.add_argument('--training', action='store_true', help='Run training benchmark')
    run_parser.add_argument('--storage', action='store_true', help='Run storage benchmark')
    run_parser.add_argument('--output', '-o', default='./results', help='Output directory for results')
    
    # Report command
    report_parser = subparsers.add_parser('report', help='Generate report from existing results')
    report_parser.add_argument('--results-dir', default='./results', help='Directory containing benchmark results')
    report_parser.add_argument('--output', '-o', help='Output file for report (default: stdout)')
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Show system information')
    
    args = parser.parse_args()
    
    if args.command == 'run':
        import torch
        
        if not torch.cuda.is_available():
            print("Error: CUDA is not available. GPU benchmarks require CUDA.", file=sys.stderr)
            sys.exit(1)
        
        output_dir = args.output
        
        if args.all:
            run_all_benchmarks(output_dir)
        else:
            os.makedirs(output_dir, exist_ok=True)
            ran_any = False
            
            if args.gpu:
                print("Running GEMM Benchmark...")
                gemm_bench.run(os.path.join(output_dir, "gemm_results.json"))
                ran_any = True
            
            if args.memory:
                print("Running Memory Benchmark...")
                memory_bench.run(os.path.join(output_dir, "memory_results.json"))
                ran_any = True
            
            if args.nccl:
                if torch.cuda.device_count() < 2:
                    print("Warning: NCCL benchmark requires at least 2 GPUs", file=sys.stderr)
                else:
                    print("Running NCCL Benchmark...")
                    nccl_bench.run(os.path.join(output_dir, "nccl_results.json"))
                    ran_any = True
            
            if args.training:
                print("Running Training Benchmark...")
                training_bench.run(os.path.join(output_dir, "training_results.json"))
                ran_any = True
            
            if args.storage:
                print("Running Storage Benchmark...")
                storage_bench.run(os.path.join(output_dir, "storage_results.json"))
                ran_any = True
            
            if not ran_any:
                print("No benchmarks selected. Use --all or specify individual benchmarks.", file=sys.stderr)
                print("Run 'chamber-bench run --help' for more information.", file=sys.stderr)
                sys.exit(1)
    
    elif args.command == 'report':
        output_file = args.output if hasattr(args, 'output') else None
        report.generate_report(args.results_dir, output_file)
    
    elif args.command == 'info':
        import torch
        import platform
        
        print("=" * 80)
        print("SYSTEM INFORMATION")
        print("=" * 80)
        print(f"Python Version: {platform.python_version()}")
        print(f"PyTorch Version: {torch.__version__}")
        print(f"CUDA Available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"CUDA Version: {torch.version.cuda}")
            print(f"cuDNN Version: {torch.backends.cudnn.version()}")
            print(f"Number of GPUs: {torch.cuda.device_count()}")
            print("")
            
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"  Compute Capability: {props.major}.{props.minor}")
                print(f"  Total Memory: {props.total_memory / (1024**3):.2f} GB")
                print(f"  Multi-Processors: {props.multi_processor_count}")
                print("")
        
        print("=" * 80)
    
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
