"""
Latency Measurement Utilities for the Experiment.

This module provides precise timing utilities and data structures
for capturing and storing latency measurements.
"""

import time
import asyncio
import sys
import os
import platform
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
import json


@dataclass
class LatencyMeasurement:
    """Single latency measurement result."""
    framework: str
    journey_id: str
    run_number: int
    turn_number: int
    user_input: str
    latency_ms: float
    response_length: int
    response_content: str
    timestamp: str
    is_warmup: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class ExperimentEnvironment:
    """Captures the experiment environment details."""
    python_version: str
    os_name: str
    os_version: str
    platform: str
    cpu_count: int
    timestamp: str
    
    @classmethod
    def capture(cls) -> "ExperimentEnvironment":
        """Capture current environment details."""
        return cls(
            python_version=sys.version,
            os_name=os.name,
            os_version=platform.version(),
            platform=platform.platform(),
            cpu_count=os.cpu_count() or 0,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class ExperimentResults:
    """Container for all experiment results."""
    experiment_id: str
    start_time: str
    end_time: Optional[str] = None
    environment: Optional[ExperimentEnvironment] = None
    config: Dict[str, Any] = field(default_factory=dict)
    measurements: List[LatencyMeasurement] = field(default_factory=list)
    
    def add_measurement(self, measurement: LatencyMeasurement) -> None:
        """Add a measurement to results."""
        self.measurements.append(measurement)
    
    def finalize(self) -> None:
        """Mark experiment as complete."""
        self.end_time = datetime.now(timezone.utc).isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "experiment_id": self.experiment_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "environment": self.environment.to_dict() if self.environment else None,
            "config": self.config,
            "measurements": [m.to_dict() for m in self.measurements],
        }
    
    def save_json(self, filepath: str) -> None:
        """Save results to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def save_csv(self, filepath: str) -> None:
        """Save measurements to CSV file."""
        if not self.measurements:
            return
        
        import csv
        
        # Get field names from first measurement
        fieldnames = list(self.measurements[0].to_dict().keys())
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for measurement in self.measurements:
                writer.writerow(measurement.to_dict())
    
    def get_non_warmup_measurements(self) -> List[LatencyMeasurement]:
        """Get only non-warmup measurements."""
        return [m for m in self.measurements if not m.is_warmup]
    
    @classmethod
    def load_json(cls, filepath: str) -> "ExperimentResults":
        """Load results from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        results = cls(
            experiment_id=data["experiment_id"],
            start_time=data["start_time"],
            end_time=data.get("end_time"),
            config=data.get("config", {}),
        )
        
        if data.get("environment"):
            results.environment = ExperimentEnvironment(**data["environment"])
        
        for m in data.get("measurements", []):
            results.measurements.append(LatencyMeasurement(**m))
        
        return results


class LatencyTimer:
    """
    Context manager for precise latency measurement.
    
    Uses time.perf_counter() for high-resolution timing.
    """
    
    def __init__(self):
        self._start: float = 0
        self._end: float = 0
        self._elapsed_ms: float = 0
        
    def __enter__(self) -> "LatencyTimer":
        self._start = time.perf_counter()
        return self
        
    def __exit__(self, *args) -> None:
        self._end = time.perf_counter()
        self._elapsed_ms = (self._end - self._start) * 1000
        
    @property
    def elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        return self._elapsed_ms


class AsyncLatencyTimer:
    """
    Async context manager for precise latency measurement.
    """
    
    def __init__(self):
        self._start: float = 0
        self._end: float = 0
        self._elapsed_ms: float = 0
        
    async def __aenter__(self) -> "AsyncLatencyTimer":
        self._start = time.perf_counter()
        return self
        
    async def __aexit__(self, *args) -> None:
        self._end = time.perf_counter()
        self._elapsed_ms = (self._end - self._start) * 1000
        
    @property
    def elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        return self._elapsed_ms


def measure_sync(func, *args, **kwargs) -> tuple:
    """
    Measure execution time of a synchronous function.
    
    Returns:
        Tuple of (result, elapsed_ms)
    """
    start = time.perf_counter()
    result = func(*args, **kwargs)
    end = time.perf_counter()
    elapsed_ms = (end - start) * 1000
    return result, elapsed_ms


async def measure_async(coro) -> tuple:
    """
    Measure execution time of an async coroutine.
    
    Returns:
        Tuple of (result, elapsed_ms)
    """
    start = time.perf_counter()
    result = await coro
    end = time.perf_counter()
    elapsed_ms = (end - start) * 1000
    return result, elapsed_ms


def generate_experiment_id() -> str:
    """Generate a unique experiment ID."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"exp_{timestamp}"


def validate_environment() -> Dict[str, Any]:
    """
    Validate the experiment environment.
    
    Returns dict with validation results and warnings.
    """
    results = {
        "valid": True,
        "warnings": [],
        "checks": {},
    }
    
    # Check OpenAI API key
    api_key = os.environ.get("OPENAI_API_KEY", "")
    results["checks"]["openai_api_key"] = bool(api_key)
    if not api_key:
        results["warnings"].append("OPENAI_API_KEY not set")
        results["valid"] = False
    
    # Check Python version
    py_version = sys.version_info
    results["checks"]["python_version"] = f"{py_version.major}.{py_version.minor}.{py_version.micro}"
    if py_version < (3, 10):
        results["warnings"].append("Python 3.10+ recommended")
    
    # Check CPU count
    cpu_count = os.cpu_count()
    results["checks"]["cpu_count"] = cpu_count
    
    # Try to import required packages
    packages = ["parlant", "langgraph", "langchain_openai", "pandas", "matplotlib", "seaborn"]
    for pkg in packages:
        try:
            __import__(pkg.replace("-", "_"))
            results["checks"][f"package_{pkg}"] = True
        except ImportError:
            results["checks"][f"package_{pkg}"] = False
            results["warnings"].append(f"Package {pkg} not installed")
    
    return results


# =============================================================================
# Statistics Helpers
# =============================================================================

def compute_statistics(measurements: List[LatencyMeasurement]) -> Dict[str, Any]:
    """
    Compute summary statistics from measurements.
    
    Returns dict with mean, median, std, p95, min, max for each framework.
    """
    import statistics
    
    # Group by framework
    by_framework: Dict[str, List[float]] = {}
    for m in measurements:
        if m.is_warmup:
            continue
        if m.framework not in by_framework:
            by_framework[m.framework] = []
        by_framework[m.framework].append(m.latency_ms)
    
    stats = {}
    for framework, latencies in by_framework.items():
        if not latencies:
            continue
        
        sorted_latencies = sorted(latencies)
        n = len(latencies)
        p95_idx = int(n * 0.95)
        
        stats[framework] = {
            "count": n,
            "mean": statistics.mean(latencies),
            "median": statistics.median(latencies),
            "stdev": statistics.stdev(latencies) if n > 1 else 0,
            "min": min(latencies),
            "max": max(latencies),
            "p95": sorted_latencies[p95_idx] if p95_idx < n else sorted_latencies[-1],
        }
    
    return stats


def format_statistics(stats: Dict[str, Any]) -> str:
    """Format statistics as a readable string."""
    lines = ["=" * 60, "EXPERIMENT STATISTICS", "=" * 60, ""]
    
    for framework, s in stats.items():
        lines.append(f"Framework: {framework.upper()}")
        lines.append("-" * 40)
        lines.append(f"  Count:  {s['count']}")
        lines.append(f"  Mean:   {s['mean']:.2f} ms")
        lines.append(f"  Median: {s['median']:.2f} ms")
        lines.append(f"  StdDev: {s['stdev']:.2f} ms")
        lines.append(f"  Min:    {s['min']:.2f} ms")
        lines.append(f"  Max:    {s['max']:.2f} ms")
        lines.append(f"  P95:    {s['p95']:.2f} ms")
        lines.append("")
    
    return "\n".join(lines)


# =============================================================================
# Test Code
# =============================================================================

def _test_timer():
    """Test the timing utilities."""
    print("Testing LatencyTimer:")
    
    with LatencyTimer() as timer:
        time.sleep(0.1)  # Sleep for 100ms
    
    print(f"  Elapsed: {timer.elapsed_ms:.2f} ms (expected ~100ms)")
    
    # Test measure_sync
    def slow_func():
        time.sleep(0.05)
        return "done"
    
    result, elapsed = measure_sync(slow_func)
    print(f"  measure_sync: {elapsed:.2f} ms (expected ~50ms)")


async def _test_async_timer():
    """Test async timing utilities."""
    print("Testing AsyncLatencyTimer:")
    
    async with AsyncLatencyTimer() as timer:
        await asyncio.sleep(0.1)
    
    print(f"  Elapsed: {timer.elapsed_ms:.2f} ms (expected ~100ms)")
    
    # Test measure_async
    async def slow_coro():
        await asyncio.sleep(0.05)
        return "done"
    
    result, elapsed = await measure_async(slow_coro())
    print(f"  measure_async: {elapsed:.2f} ms (expected ~50ms)")


if __name__ == "__main__":
    _test_timer()
    asyncio.run(_test_async_timer())
    
    print("\nEnvironment validation:")
    validation = validate_environment()
    for key, value in validation["checks"].items():
        status = "✓" if value else "✗"
        print(f"  {status} {key}: {value}")
    
    if validation["warnings"]:
        print("\nWarnings:")
        for warning in validation["warnings"]:
            print(f"  ⚠ {warning}")
