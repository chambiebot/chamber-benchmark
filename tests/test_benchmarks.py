"""Basic tests for Chamber Benchmark Suite"""

import pytest
import torch
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from chamber_benchmark import gemm_bench, memory_bench, training_bench


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestGEMMBenchmark:
    """Test GEMM benchmark functionality."""
    
    def test_benchmark_creation(self):
        """Test that benchmark can be created."""
        bench = gemm_bench.GEMMBenchmark()
        assert bench.device.type == 'cuda'
        assert bench.gpu_name is not None
    
    def test_small_matmul(self):
        """Test small matrix multiplication."""
        bench = gemm_bench.GEMMBenchmark()
        result = bench.benchmark_matmul(
            128, 128, 128,
            torch.float32,
            num_iterations=10,
            warmup_iterations=2
        )
        
        assert 'tflops' in result
        assert result['tflops'] > 0
        assert 'efficiency_percent' in result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestMemoryBenchmark:
    """Test memory benchmark functionality."""
    
    def test_benchmark_creation(self):
        """Test that benchmark can be created."""
        bench = memory_bench.MemoryBenchmark()
        assert bench.device.type == 'cuda'
        assert bench.gpu_name is not None
    
    def test_small_copy(self):
        """Test small memory copy."""
        bench = memory_bench.MemoryBenchmark()
        result = bench.benchmark_copy(
            size_mb=1,
            num_iterations=10,
            warmup_iterations=2
        )
        
        assert 'bandwidth_gb_s' in result
        assert result['bandwidth_gb_s'] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestTrainingBenchmark:
    """Test training benchmark functionality."""
    
    def test_benchmark_creation(self):
        """Test that benchmark can be created."""
        bench = training_bench.TrainingBenchmark()
        assert bench.device.type == 'cuda'
        assert bench.gpu_name is not None
    
    def test_model_creation(self):
        """Test that model can be created."""
        bench = training_bench.TrainingBenchmark()
        model = bench.create_resnet50()
        assert model is not None
    
    def test_small_training(self):
        """Test small training run."""
        bench = training_bench.TrainingBenchmark()
        result = bench.benchmark_training(
            batch_size=2,
            num_iterations=5,
            warmup_iterations=1
        )
        
        assert 'images_per_second' in result
        assert result['images_per_second'] > 0


class TestImports:
    """Test that all modules can be imported."""
    
    def test_import_gemm(self):
        """Test GEMM module import."""
        from chamber_benchmark import gemm_bench
        assert gemm_bench is not None
    
    def test_import_memory(self):
        """Test memory module import."""
        from chamber_benchmark import memory_bench
        assert memory_bench is not None
    
    def test_import_nccl(self):
        """Test NCCL module import."""
        from chamber_benchmark import nccl_bench
        assert nccl_bench is not None
    
    def test_import_training(self):
        """Test training module import."""
        from chamber_benchmark import training_bench
        assert training_bench is not None
    
    def test_import_storage(self):
        """Test storage module import."""
        from chamber_benchmark import storage_bench
        assert storage_bench is not None
    
    def test_import_report(self):
        """Test report module import."""
        from chamber_benchmark import report
        assert report is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
