"""Storage and Data Loading Benchmark

Tests dataset read speed from local SSD, NFS, and S3.
"""

import torch
import time
from typing import Dict, List, Optional
from pathlib import Path
import tempfile
import shutil
import os


class StorageBenchmark:
    """Benchmark storage and data loading performance."""
    
    def __init__(self):
        self.temp_dirs = []
    
    def cleanup(self):
        """Clean up temporary directories."""
        for temp_dir in self.temp_dirs:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
        self.temp_dirs = []
    
    def create_dummy_dataset(
        self,
        path: str,
        num_files: int,
        file_size_mb: int,
    ) -> str:
        """Create dummy dataset for benchmarking."""
        os.makedirs(path, exist_ok=True)
        
        file_size_bytes = file_size_mb * 1024 * 1024
        data = b'0' * file_size_bytes
        
        for i in range(num_files):
            file_path = os.path.join(path, f"data_{i:04d}.bin")
            with open(file_path, 'wb') as f:
                f.write(data)
        
        return path
    
    def benchmark_sequential_read(
        self,
        path: str,
        num_files: int,
        file_size_mb: int,
    ) -> Dict:
        """Benchmark sequential file reading."""
        
        file_size_bytes = file_size_mb * 1024 * 1024
        
        start_time = time.time()
        total_bytes = 0
        
        for i in range(num_files):
            file_path = os.path.join(path, f"data_{i:04d}.bin")
            with open(file_path, 'rb') as f:
                data = f.read()
                total_bytes += len(data)
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        throughput_mb_s = (total_bytes / (1024 * 1024)) / elapsed_time
        
        return {
            "operation": "sequential_read",
            "num_files": num_files,
            "file_size_mb": file_size_mb,
            "total_mb": total_bytes / (1024 * 1024),
            "throughput_mb_s": throughput_mb_s,
            "time_s": elapsed_time,
        }
    
    def benchmark_random_read(
        self,
        path: str,
        num_files: int,
        file_size_mb: int,
        num_reads: int = 100,
    ) -> Dict:
        """Benchmark random file reading (simulates random access patterns)."""
        
        import random
        file_indices = [random.randint(0, num_files - 1) for _ in range(num_reads)]
        
        start_time = time.time()
        total_bytes = 0
        
        for idx in file_indices:
            file_path = os.path.join(path, f"data_{idx:04d}.bin")
            with open(file_path, 'rb') as f:
                data = f.read()
                total_bytes += len(data)
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        throughput_mb_s = (total_bytes / (1024 * 1024)) / elapsed_time
        iops = num_reads / elapsed_time
        
        return {
            "operation": "random_read",
            "num_files": num_files,
            "file_size_mb": file_size_mb,
            "num_reads": num_reads,
            "total_mb": total_bytes / (1024 * 1024),
            "throughput_mb_s": throughput_mb_s,
            "iops": iops,
            "time_s": elapsed_time,
        }
    
    def benchmark_dataloader(
        self,
        path: str,
        num_files: int,
        file_size_mb: int,
        batch_size: int = 32,
        num_workers: int = 4,
    ) -> Dict:
        """Benchmark PyTorch DataLoader with workers."""
        
        from torch.utils.data import Dataset, DataLoader
        
        class DummyDataset(Dataset):
            def __init__(self, path, num_files, file_size_mb):
                self.path = path
                self.num_files = num_files
                self.file_size_mb = file_size_mb
            
            def __len__(self):
                return self.num_files
            
            def __getitem__(self, idx):
                file_path = os.path.join(self.path, f"data_{idx:04d}.bin")
                with open(file_path, 'rb') as f:
                    data = f.read()
                # Convert to tensor (simulating image loading)
                # Use a smaller representation to avoid memory issues
                return torch.zeros(100, dtype=torch.float32)
        
        dataset = DummyDataset(path, num_files, file_size_mb)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
        )
        
        # Warmup
        for batch in dataloader:
            pass
        
        # Benchmark
        start_time = time.time()
        total_samples = 0
        
        for batch in dataloader:
            total_samples += len(batch)
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        throughput_samples_s = total_samples / elapsed_time
        
        return {
            "operation": "dataloader",
            "num_files": num_files,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "throughput_samples_s": throughput_samples_s,
            "time_s": elapsed_time,
        }
    
    def benchmark_storage_type(
        self,
        storage_path: str,
        storage_type: str,
        num_files: int = 100,
        file_size_mb: int = 10,
    ) -> Dict:
        """Benchmark a specific storage type."""
        
        print(f"  Setting up {num_files} files ({file_size_mb} MB each)...")
        
        # Create dataset
        dataset_path = os.path.join(storage_path, "benchmark_data")
        self.create_dummy_dataset(dataset_path, num_files, file_size_mb)
        
        results = {
            "storage_type": storage_type,
            "storage_path": storage_path,
            "benchmarks": []
        }
        
        # Sequential read
        print("    Sequential read...")
        try:
            result = self.benchmark_sequential_read(dataset_path, num_files, file_size_mb)
            results["benchmarks"].append(result)
            print(f"      {result['throughput_mb_s']:.2f} MB/s")
        except Exception as e:
            print(f"      Failed: {e}")
        
        # Random read
        print("    Random read...")
        try:
            result = self.benchmark_random_read(dataset_path, num_files, file_size_mb)
            results["benchmarks"].append(result)
            print(f"      {result['throughput_mb_s']:.2f} MB/s, {result['iops']:.2f} IOPS")
        except Exception as e:
            print(f"      Failed: {e}")
        
        # DataLoader
        print("    DataLoader (4 workers)...")
        try:
            result = self.benchmark_dataloader(dataset_path, num_files, file_size_mb)
            results["benchmarks"].append(result)
            print(f"      {result['throughput_samples_s']:.2f} samples/s")
        except Exception as e:
            print(f"      Failed: {e}")
        
        # Cleanup
        shutil.rmtree(dataset_path)
        
        return results
    
    def run_benchmark(
        self,
        storage_paths: Optional[Dict[str, str]] = None,
    ) -> Dict:
        """Run storage benchmark suite."""
        
        if storage_paths is None:
            # Default: use temp directory for local SSD
            storage_paths = {
                "local_ssd": tempfile.gettempdir(),
            }
        
        results = {
            "storage_benchmarks": []
        }
        
        for storage_type, storage_path in storage_paths.items():
            print(f"\nTesting {storage_type} at {storage_path}...")
            
            # Verify path exists and is writable
            if not os.path.exists(storage_path):
                print(f"  Path does not exist, skipping")
                continue
            
            if not os.access(storage_path, os.W_OK):
                print(f"  Path is not writable, skipping")
                continue
            
            try:
                result = self.benchmark_storage_type(
                    storage_path,
                    storage_type,
                    num_files=100,
                    file_size_mb=10,
                )
                results["storage_benchmarks"].append(result)
            except Exception as e:
                print(f"  Benchmark failed: {e}")
        
        return results


def run(output_file: str = None, storage_paths: Optional[Dict[str, str]] = None) -> Dict:
    """Run storage benchmark and optionally save results."""
    print("Running Storage Benchmark...")
    print("=" * 60)
    
    bench = StorageBenchmark()
    
    try:
        results = bench.run_benchmark(storage_paths)
        
        if output_file:
            import json
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to {output_file}")
        
        return results
    finally:
        bench.cleanup()
