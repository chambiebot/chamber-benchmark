"""Training Benchmark

Standardized ResNet-50 training benchmark for throughput comparison.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple
import time


class TrainingBenchmark:
    """Benchmark training throughput with ResNet-50."""
    
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        
        self.gpu_name = torch.cuda.get_device_name(0)
        self.gpu_properties = torch.cuda.get_device_properties(0)
    
    def create_resnet50(self, num_classes: int = 1000) -> nn.Module:
        """Create ResNet-50 model."""
        try:
            # Try to use torchvision if available
            import torchvision.models as models
            model = models.resnet50(weights=None)
            return model.to(self.device)
        except ImportError:
            # Fallback: simple ResNet-like model for benchmarking
            print("  Warning: torchvision not found, using simplified model")
            return self._create_simple_resnet().to(self.device)
    
    def _create_simple_resnet(self) -> nn.Module:
        """Create a simplified ResNet-like model for benchmarking."""
        class SimpleResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
                self.bn1 = nn.BatchNorm2d(64)
                self.relu = nn.ReLU(inplace=True)
                self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
                
                # Simplified residual blocks
                self.layer1 = self._make_layer(64, 256, 3)
                self.layer2 = self._make_layer(256, 512, 4)
                self.layer3 = self._make_layer(512, 1024, 6)
                self.layer4 = self._make_layer(1024, 2048, 3)
                
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(2048, 1000)
            
            def _make_layer(self, in_channels, out_channels, blocks):
                layers = []
                layers.append(nn.Conv2d(in_channels, out_channels, 3, padding=1))
                layers.append(nn.BatchNorm2d(out_channels))
                layers.append(nn.ReLU(inplace=True))
                for _ in range(blocks - 1):
                    layers.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))
                    layers.append(nn.BatchNorm2d(out_channels))
                    layers.append(nn.ReLU(inplace=True))
                return nn.Sequential(*layers)
            
            def forward(self, x):
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.relu(x)
                x = self.maxpool(x)
                
                x = self.layer1(x)
                x = self.layer2(x)
                x = self.layer3(x)
                x = self.layer4(x)
                
                x = self.avgpool(x)
                x = torch.flatten(x, 1)
                x = self.fc(x)
                return x
        
        return SimpleResNet()
    
    def benchmark_training(
        self,
        batch_size: int,
        image_size: int = 224,
        num_iterations: int = 100,
        warmup_iterations: int = 10,
        use_amp: bool = False,
    ) -> Dict:
        """Benchmark training throughput for given batch size."""
        
        # Create model and optimizer
        model = self.create_resnet50()
        model.train()
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        criterion = nn.CrossEntropyLoss()
        
        # Create dummy data
        images = torch.randn(
            batch_size, 3, image_size, image_size,
            device=self.device, dtype=torch.float32
        )
        labels = torch.randint(0, 1000, (batch_size,), device=self.device)
        
        # Setup AMP if requested
        scaler = torch.cuda.amp.GradScaler() if use_amp else None
        
        # Warmup
        for _ in range(warmup_iterations):
            optimizer.zero_grad()
            
            if use_amp:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(num_iterations):
            optimizer.zero_grad()
            
            if use_amp:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        
        end_event.record()
        torch.cuda.synchronize()
        
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed_time_s = elapsed_time_ms / 1000.0
        
        # Calculate throughput
        images_per_second = (batch_size * num_iterations) / elapsed_time_s
        time_per_batch_ms = elapsed_time_ms / num_iterations
        
        return {
            "batch_size": batch_size,
            "image_size": image_size,
            "use_amp": use_amp,
            "images_per_second": images_per_second,
            "time_per_batch_ms": time_per_batch_ms,
            "total_time_s": elapsed_time_s,
        }
    
    def benchmark_inference(
        self,
        batch_size: int,
        image_size: int = 224,
        num_iterations: int = 100,
        warmup_iterations: int = 10,
    ) -> Dict:
        """Benchmark inference throughput."""
        
        model = self.create_resnet50()
        model.eval()
        
        images = torch.randn(
            batch_size, 3, image_size, image_size,
            device=self.device, dtype=torch.float32
        )
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup_iterations):
                _ = model(images)
                torch.cuda.synchronize()
        
        # Benchmark
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        with torch.no_grad():
            start_event.record()
            for _ in range(num_iterations):
                _ = model(images)
            end_event.record()
        
        torch.cuda.synchronize()
        elapsed_time_ms = start_event.elapsed_time(end_event)
        elapsed_time_s = elapsed_time_ms / 1000.0
        
        images_per_second = (batch_size * num_iterations) / elapsed_time_s
        time_per_batch_ms = elapsed_time_ms / num_iterations
        
        return {
            "batch_size": batch_size,
            "image_size": image_size,
            "mode": "inference",
            "images_per_second": images_per_second,
            "time_per_batch_ms": time_per_batch_ms,
            "total_time_s": elapsed_time_s,
        }
    
    def run_benchmark(self, batch_sizes: List[int] = None) -> Dict:
        """Run full training benchmark suite."""
        if batch_sizes is None:
            batch_sizes = [32, 64, 128, 256]
        
        results = {
            "gpu_name": self.gpu_name,
            "gpu_memory_gb": self.gpu_properties.total_memory / (1024**3),
            "model": "ResNet-50",
            "benchmarks": []
        }
        
        for batch_size in batch_sizes:
            print(f"\n  Batch size: {batch_size}")
            
            # Check if batch size fits in memory (rough estimate)
            estimated_memory_gb = (batch_size * 3 * 224 * 224 * 4) / (1024**3) * 4
            if estimated_memory_gb > results["gpu_memory_gb"] * 0.8:
                print(f"    Skipping (estimated {estimated_memory_gb:.1f} GB, "
                      f"available {results['gpu_memory_gb']:.1f} GB)")
                continue
            
            # Training without AMP
            try:
                print("    Training (FP32)...")
                result = self.benchmark_training(batch_size, use_amp=False)
                results["benchmarks"].append({
                    "mode": "training_fp32",
                    **result
                })
                print(f"      {result['images_per_second']:.2f} images/sec "
                      f"({result['time_per_batch_ms']:.2f} ms/batch)")
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"      OOM - skipping larger batches")
                    break
                else:
                    print(f"      Failed: {e}")
            
            # Training with AMP
            try:
                print("    Training (AMP/FP16)...")
                result = self.benchmark_training(batch_size, use_amp=True)
                results["benchmarks"].append({
                    "mode": "training_amp",
                    **result
                })
                print(f"      {result['images_per_second']:.2f} images/sec "
                      f"({result['time_per_batch_ms']:.2f} ms/batch)")
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"      OOM")
                else:
                    print(f"      Failed: {e}")
            
            # Inference
            try:
                print("    Inference...")
                result = self.benchmark_inference(batch_size)
                results["benchmarks"].append(result)
                print(f"      {result['images_per_second']:.2f} images/sec "
                      f"({result['time_per_batch_ms']:.2f} ms/batch)")
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"      OOM")
                else:
                    print(f"      Failed: {e}")
            
            # Clear cache between batch sizes
            torch.cuda.empty_cache()
        
        return results


def run(output_file: str = None) -> Dict:
    """Run training benchmark and optionally save results."""
    print("Running Training Benchmark (ResNet-50)...")
    print("=" * 60)
    
    bench = TrainingBenchmark()
    results = bench.run_benchmark()
    
    if output_file:
        import json
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_file}")
    
    return results
