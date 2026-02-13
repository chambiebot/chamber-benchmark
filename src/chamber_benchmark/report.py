"""Benchmark Report Generation

Generates reports comparing results to known baselines.
"""

import json
from typing import Dict, List, Optional
from datetime import datetime


# Known baseline performance for common GPUs
GPU_BASELINES = {
    "A100": {
        "gemm": {
            "fp32_tflops": 19.5,
            "fp16_tflops": 312,
            "bf16_tflops": 312,
        },
        "memory": {
            "bandwidth_gb_s": 1555,  # 40GB model
        },
        "training": {
            "resnet50_fp32_imgs_s": 800,  # batch_size=128, approximate
            "resnet50_amp_imgs_s": 2500,
        }
    },
    "A100-80GB": {
        "gemm": {
            "fp32_tflops": 19.5,
            "fp16_tflops": 312,
            "bf16_tflops": 312,
        },
        "memory": {
            "bandwidth_gb_s": 2039,
        },
        "training": {
            "resnet50_fp32_imgs_s": 800,
            "resnet50_amp_imgs_s": 2500,
        }
    },
    "H100": {
        "gemm": {
            "fp32_tflops": 67,
            "fp16_tflops": 989,
            "bf16_tflops": 989,
            "fp8_tflops": 1979,
        },
        "memory": {
            "bandwidth_gb_s": 3352,
        },
        "training": {
            "resnet50_fp32_imgs_s": 1500,
            "resnet50_amp_imgs_s": 5000,
        }
    },
    "V100": {
        "gemm": {
            "fp32_tflops": 15.7,
            "fp16_tflops": 125,
        },
        "memory": {
            "bandwidth_gb_s": 900,
        },
        "training": {
            "resnet50_fp32_imgs_s": 400,
            "resnet50_amp_imgs_s": 1200,
        }
    },
}


class BenchmarkReport:
    """Generate benchmark reports with comparisons to baselines."""
    
    def __init__(self):
        self.results = {}
    
    def load_results(self, file_path: str) -> Dict:
        """Load benchmark results from JSON file."""
        with open(file_path, 'r') as f:
            return json.load(f)
    
    def detect_gpu_type(self, gpu_name: str) -> Optional[str]:
        """Detect GPU type from name."""
        for gpu_type in GPU_BASELINES.keys():
            if gpu_type.replace("-", " ") in gpu_name or gpu_type in gpu_name:
                return gpu_type
        return None
    
    def compare_to_baseline(
        self,
        value: float,
        baseline: float,
        higher_is_better: bool = True
    ) -> Dict:
        """Compare value to baseline and return status."""
        if baseline == 0:
            return {"status": "unknown", "percent": 0}
        
        percent = (value / baseline) * 100
        
        if higher_is_better:
            if percent >= 95:
                status = "excellent"
            elif percent >= 85:
                status = "good"
            elif percent >= 70:
                status = "fair"
            else:
                status = "poor"
        else:
            if percent <= 105:
                status = "excellent"
            elif percent <= 120:
                status = "good"
            elif percent <= 150:
                status = "fair"
            else:
                status = "poor"
        
        return {"status": status, "percent": percent}
    
    def generate_gemm_report(self, results: Dict) -> str:
        """Generate GEMM benchmark report."""
        lines = []
        lines.append("GEMM Benchmark Results")
        lines.append("=" * 80)
        lines.append(f"GPU: {results.get('gpu_name', 'Unknown')}")
        lines.append(f"GPU Memory: {results.get('gpu_memory_gb', 0):.1f} GB")
        lines.append("")
        
        gpu_type = self.detect_gpu_type(results.get('gpu_name', ''))
        baseline = GPU_BASELINES.get(gpu_type, {}).get('gemm', {}) if gpu_type else {}
        
        lines.append(f"{'Precision':<12} {'Size':<20} {'TFLOPS':<12} {'Theoretical':<12} {'Efficiency':<12} {'Status':<12}")
        lines.append("-" * 80)
        
        for bench in results.get('benchmarks', []):
            dtype = bench.get('dtype', '').split('.')[-1]
            size = bench.get('matrix_size', '')
            tflops = bench.get('tflops', 0)
            theoretical = bench.get('theoretical_tflops', 0)
            efficiency = bench.get('efficiency_percent', 0)
            
            # Compare to baseline if available
            baseline_key = f"{dtype}_tflops"
            status = "N/A"
            if baseline and baseline_key in baseline:
                comparison = self.compare_to_baseline(tflops, baseline[baseline_key])
                status = comparison['status']
            
            lines.append(
                f"{dtype:<12} {size:<20} {tflops:>10.2f} {theoretical:>10.2f} "
                f"{efficiency:>10.1f}% {status:<12}"
            )
        
        return "\n".join(lines)
    
    def generate_memory_report(self, results: Dict) -> str:
        """Generate memory benchmark report."""
        lines = []
        lines.append("\nMemory Bandwidth Results")
        lines.append("=" * 80)
        lines.append(f"GPU: {results.get('gpu_name', 'Unknown')}")
        lines.append(f"Theoretical Bandwidth: {results.get('theoretical_bandwidth_gb_s', 0):.1f} GB/s")
        lines.append("")
        
        gpu_type = self.detect_gpu_type(results.get('gpu_name', ''))
        baseline = GPU_BASELINES.get(gpu_type, {}).get('memory', {}) if gpu_type else {}
        
        lines.append(f"{'Operation':<15} {'Size (MB)':<12} {'Bandwidth (GB/s)':<20} {'Efficiency':<12} {'Status':<12}")
        lines.append("-" * 80)
        
        for bench in results.get('benchmarks', []):
            operation = bench.get('operation', '')
            size_mb = bench.get('size_mb', 0)
            bandwidth = bench.get('bandwidth_gb_s', 0)
            efficiency = bench.get('efficiency_percent', 0)
            
            status = "N/A"
            if baseline and 'bandwidth_gb_s' in baseline and efficiency > 0:
                comparison = self.compare_to_baseline(efficiency, 100)
                status = comparison['status']
            
            lines.append(
                f"{operation:<15} {size_mb:>10} {bandwidth:>18.2f} "
                f"{efficiency:>10.1f}% {status:<12}"
            )
        
        return "\n".join(lines)
    
    def generate_training_report(self, results: Dict) -> str:
        """Generate training benchmark report."""
        lines = []
        lines.append("\nTraining Benchmark Results (ResNet-50)")
        lines.append("=" * 80)
        lines.append(f"GPU: {results.get('gpu_name', 'Unknown')}")
        lines.append(f"Model: {results.get('model', 'Unknown')}")
        lines.append("")
        
        gpu_type = self.detect_gpu_type(results.get('gpu_name', ''))
        baseline = GPU_BASELINES.get(gpu_type, {}).get('training', {}) if gpu_type else {}
        
        lines.append(f"{'Mode':<20} {'Batch Size':<12} {'Images/sec':<15} {'ms/batch':<12} {'Status':<12}")
        lines.append("-" * 80)
        
        for bench in results.get('benchmarks', []):
            mode = bench.get('mode', '')
            batch_size = bench.get('batch_size', 0)
            imgs_per_sec = bench.get('images_per_second', 0)
            time_ms = bench.get('time_per_batch_ms', 0)
            
            status = "N/A"
            # Compare for batch_size=128 if available
            if batch_size == 128 and baseline:
                if 'fp32' in mode and 'resnet50_fp32_imgs_s' in baseline:
                    comparison = self.compare_to_baseline(imgs_per_sec, baseline['resnet50_fp32_imgs_s'])
                    status = comparison['status']
                elif 'amp' in mode and 'resnet50_amp_imgs_s' in baseline:
                    comparison = self.compare_to_baseline(imgs_per_sec, baseline['resnet50_amp_imgs_s'])
                    status = comparison['status']
            
            lines.append(
                f"{mode:<20} {batch_size:>10} {imgs_per_sec:>13.2f} "
                f"{time_ms:>10.2f} {status:<12}"
            )
        
        return "\n".join(lines)
    
    def generate_storage_report(self, results: Dict) -> str:
        """Generate storage benchmark report."""
        lines = []
        lines.append("\nStorage Benchmark Results")
        lines.append("=" * 80)
        
        for storage_result in results.get('storage_benchmarks', []):
            storage_type = storage_result.get('storage_type', 'Unknown')
            lines.append(f"\nStorage Type: {storage_type}")
            lines.append(f"Path: {storage_result.get('storage_path', 'Unknown')}")
            lines.append("-" * 80)
            
            lines.append(f"{'Operation':<20} {'Metric':<30} {'Value':<20}")
            lines.append("-" * 80)
            
            for bench in storage_result.get('benchmarks', []):
                operation = bench.get('operation', '')
                
                if operation == 'sequential_read':
                    throughput = bench.get('throughput_mb_s', 0)
                    lines.append(f"{operation:<20} {'Throughput (MB/s)':<30} {throughput:>18.2f}")
                elif operation == 'random_read':
                    throughput = bench.get('throughput_mb_s', 0)
                    iops = bench.get('iops', 0)
                    lines.append(f"{operation:<20} {'Throughput (MB/s)':<30} {throughput:>18.2f}")
                    lines.append(f"{'':20} {'IOPS':<30} {iops:>18.2f}")
                elif operation == 'dataloader':
                    throughput = bench.get('throughput_samples_s', 0)
                    lines.append(f"{operation:<20} {'Samples/sec':<30} {throughput:>18.2f}")
        
        return "\n".join(lines)
    
    def generate_full_report(self, results_dir: str = ".") -> str:
        """Generate full report from all benchmark results."""
        import os
        
        lines = []
        lines.append("=" * 80)
        lines.append("CHAMBER BENCHMARK REPORT")
        lines.append("=" * 80)
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        
        # Try to load each benchmark result
        benchmark_files = {
            'gemm': 'gemm_results.json',
            'memory': 'memory_results.json',
            'training': 'training_results.json',
            'storage': 'storage_results.json',
        }
        
        for bench_type, filename in benchmark_files.items():
            filepath = os.path.join(results_dir, filename)
            if os.path.exists(filepath):
                try:
                    results = self.load_results(filepath)
                    
                    if bench_type == 'gemm':
                        lines.append(self.generate_gemm_report(results))
                    elif bench_type == 'memory':
                        lines.append(self.generate_memory_report(results))
                    elif bench_type == 'training':
                        lines.append(self.generate_training_report(results))
                    elif bench_type == 'storage':
                        lines.append(self.generate_storage_report(results))
                    
                    lines.append("")
                except Exception as e:
                    lines.append(f"\nError loading {filename}: {e}\n")
        
        lines.append("=" * 80)
        lines.append("Status Legend:")
        lines.append("  excellent: >= 95% of expected performance")
        lines.append("  good:      >= 85% of expected performance")
        lines.append("  fair:      >= 70% of expected performance")
        lines.append("  poor:      < 70% of expected performance")
        lines.append("=" * 80)
        
        return "\n".join(lines)


def generate_report(results_dir: str = ".", output_file: str = None) -> str:
    """Generate benchmark report from results directory."""
    reporter = BenchmarkReport()
    report = reporter.generate_full_report(results_dir)
    
    print(report)
    
    if output_file:
        with open(output_file, 'w') as f:
            f.write(report)
        print(f"\nReport saved to {output_file}")
    
    return report
