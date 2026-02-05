#!/usr/bin/env python3
"""
Experiment Runner for Parlant vs LangGraph Latency Comparison.

This module orchestrates the latency comparison experiment:
1. Initializes both frameworks
2. Runs warm-up iterations
3. Executes measured runs with randomized framework order
4. Collects and saves results
"""

import asyncio
import argparse
import random
import time
import os
import sys
from datetime import datetime, timezone
from typing import List, Optional

# Try to import tqdm, fall back to simple progress indicator
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    
    class SimpleTqdm:
        """Simple progress indicator when tqdm is not available."""
        def __init__(self, total: int, desc: str = ""):
            self.total = total
            self.current = 0
            self.desc = desc
            
        def __enter__(self):
            print(f"{self.desc}: 0/{self.total}", end="", flush=True)
            return self
            
        def __exit__(self, *args):
            print()  # New line
            
        def update(self, n: int = 1):
            self.current += n
            print(f"\r{self.desc}: {self.current}/{self.total}", end="", flush=True)
    
    tqdm = SimpleTqdm

from config import (
    JOURNEYS,
    EXPERIMENT_CONFIG,
    FRAMEWORK_PARLANT,
    FRAMEWORK_LANGGRAPH,
    FRAMEWORKS,
    MODEL_NAME,
    TEMPERATURE,
    MAX_TOKENS,
)
from measure import (
    LatencyMeasurement,
    ExperimentResults,
    ExperimentEnvironment,
    LatencyTimer,
    AsyncLatencyTimer,
    generate_experiment_id,
    validate_environment,
    compute_statistics,
    format_statistics,
)
from parlant_bot import create_parlant_bot, ParlantBot, MockParlantBot
from langgraph_bot import create_langgraph_bot, LangGraphBot, MockLangGraphBot


class ExperimentRunner:
    """
    Orchestrates the latency comparison experiment.
    
    Runs both Parlant and LangGraph bots through identical user journeys,
    measuring response latency for each turn.
    """
    
    def __init__(
        self,
        runs_per_journey: int = EXPERIMENT_CONFIG.runs_per_journey,
        warmup_runs: int = EXPERIMENT_CONFIG.warmup_runs,
        cooldown_seconds: float = EXPERIMENT_CONFIG.cooldown_seconds,
        use_mock: bool = False,
        results_dir: str = EXPERIMENT_CONFIG.results_dir,
    ):
        self.runs_per_journey = runs_per_journey
        self.warmup_runs = warmup_runs
        self.cooldown_seconds = cooldown_seconds
        self.use_mock = use_mock
        self.results_dir = results_dir
        
        self.parlant_bot: Optional[ParlantBot | MockParlantBot] = None
        self.langgraph_bot: Optional[LangGraphBot | MockLangGraphBot] = None
        self.results: Optional[ExperimentResults] = None
        
    async def initialize(self) -> None:
        """Initialize both bots."""
        print("Initializing bots...")
        
        # Create bots
        self.parlant_bot = create_parlant_bot(use_mock=self.use_mock)
        self.langgraph_bot = create_langgraph_bot(use_mock=self.use_mock)
        
        # Initialize Parlant (async)
        await self.parlant_bot.initialize()
        print("  ✓ Parlant initialized")
        
        # Initialize LangGraph (sync)
        self.langgraph_bot.initialize()
        print("  ✓ LangGraph initialized")
        
        # Create results container
        self.results = ExperimentResults(
            experiment_id=generate_experiment_id(),
            start_time=datetime.now(timezone.utc).isoformat(),
            environment=ExperimentEnvironment.capture(),
            config={
                "model_name": MODEL_NAME,
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
                "runs_per_journey": self.runs_per_journey,
                "warmup_runs": self.warmup_runs,
                "cooldown_seconds": self.cooldown_seconds,
                "use_mock": self.use_mock,
                "journeys": [j.id for j in JOURNEYS],
            },
        )
        
        # Ensure results directory exists
        os.makedirs(self.results_dir, exist_ok=True)
        
    async def shutdown(self) -> None:
        """Shutdown both bots."""
        print("Shutting down bots...")
        
        if self.parlant_bot:
            await self.parlant_bot.shutdown()
        if self.langgraph_bot:
            self.langgraph_bot.shutdown()
            
        print("  ✓ Bots shut down")
        
    async def run_parlant_journey(
        self,
        journey_id: str,
        run_number: int,
        is_warmup: bool = False,
    ) -> List[LatencyMeasurement]:
        """
        Run a single journey through Parlant.
        
        Returns list of measurements for each turn.
        """
        journey = next(j for j in JOURNEYS if j.id == journey_id)
        measurements = []
        
        # Create fresh session
        await self.parlant_bot.create_session()
        
        for turn in journey.turns:
            # Measure latency
            async with AsyncLatencyTimer() as timer:
                response = await self.parlant_bot.send_message(turn.user_input)
            
            measurement = LatencyMeasurement(
                framework=FRAMEWORK_PARLANT,
                journey_id=journey_id,
                run_number=run_number,
                turn_number=turn.turn_number,
                user_input=turn.user_input,
                latency_ms=timer.elapsed_ms,
                response_length=response.response_length,
                response_content=response.content[:500],  # Truncate for storage
                timestamp=datetime.now(timezone.utc).isoformat(),
                is_warmup=is_warmup,
            )
            measurements.append(measurement)
            
            # Brief pause between turns
            await asyncio.sleep(0.1)
        
        # Close session
        await self.parlant_bot.close_session()
        
        return measurements
    
    def run_langgraph_journey(
        self,
        journey_id: str,
        run_number: int,
        is_warmup: bool = False,
    ) -> List[LatencyMeasurement]:
        """
        Run a single journey through LangGraph.
        
        Returns list of measurements for each turn.
        """
        journey = next(j for j in JOURNEYS if j.id == journey_id)
        measurements = []
        
        # Create fresh session
        self.langgraph_bot.create_session()
        
        for turn in journey.turns:
            # Measure latency
            with LatencyTimer() as timer:
                response = self.langgraph_bot.send_message(turn.user_input)
            
            measurement = LatencyMeasurement(
                framework=FRAMEWORK_LANGGRAPH,
                journey_id=journey_id,
                run_number=run_number,
                turn_number=turn.turn_number,
                user_input=turn.user_input,
                latency_ms=timer.elapsed_ms,
                response_length=response.response_length,
                response_content=response.content[:500],  # Truncate for storage
                timestamp=datetime.now(timezone.utc).isoformat(),
                is_warmup=is_warmup,
            )
            measurements.append(measurement)
            
            # Brief pause between turns
            time.sleep(0.1)
        
        # Close session
        self.langgraph_bot.close_session()
        
        return measurements
    
    async def run_warmup(self) -> None:
        """Run warm-up iterations for both frameworks."""
        print(f"\nRunning {self.warmup_runs} warm-up iterations...")
        
        for i in range(self.warmup_runs):
            for journey in JOURNEYS:
                # Parlant warm-up
                measurements = await self.run_parlant_journey(
                    journey.id, run_number=i + 1, is_warmup=True
                )
                for m in measurements:
                    self.results.add_measurement(m)
                
                await asyncio.sleep(self.cooldown_seconds)
                
                # LangGraph warm-up
                measurements = self.run_langgraph_journey(
                    journey.id, run_number=i + 1, is_warmup=True
                )
                for m in measurements:
                    self.results.add_measurement(m)
                
                await asyncio.sleep(self.cooldown_seconds)
        
        print(f"  ✓ Warm-up complete")
    
    async def run_measured_iterations(self) -> None:
        """Run the measured experiment iterations."""
        total_runs = self.runs_per_journey * len(JOURNEYS) * len(FRAMEWORKS)
        
        print(f"\nRunning {self.runs_per_journey} measured iterations per journey...")
        print(f"Total runs: {total_runs}")
        
        with tqdm(total=total_runs, desc="Experiment progress") as pbar:
            for run_num in range(1, self.runs_per_journey + 1):
                for journey in JOURNEYS:
                    # Randomize framework order to avoid order effects
                    frameworks = FRAMEWORKS.copy()
                    random.shuffle(frameworks)
                    
                    for framework in frameworks:
                        if framework == FRAMEWORK_PARLANT:
                            measurements = await self.run_parlant_journey(
                                journey.id, run_number=run_num, is_warmup=False
                            )
                        else:
                            measurements = self.run_langgraph_journey(
                                journey.id, run_number=run_num, is_warmup=False
                            )
                        
                        for m in measurements:
                            self.results.add_measurement(m)
                        
                        pbar.update(1)
                        
                        # Cooldown between runs
                        await asyncio.sleep(self.cooldown_seconds)
        
        print(f"  ✓ Measured iterations complete")
    
    async def run_experiment(self) -> ExperimentResults:
        """
        Run the complete experiment.
        
        Returns the ExperimentResults object.
        """
        print("=" * 60)
        print("PARLANT vs LANGGRAPH LATENCY EXPERIMENT")
        print("=" * 60)
        print(f"Model: {MODEL_NAME}")
        print(f"Temperature: {TEMPERATURE}")
        print(f"Max tokens: {MAX_TOKENS}")
        print(f"Runs per journey: {self.runs_per_journey}")
        print(f"Warm-up runs: {self.warmup_runs}")
        print(f"Mock mode: {self.use_mock}")
        print("=" * 60)
        
        await self.initialize()
        await self.run_warmup()
        await self.run_measured_iterations()
        
        # Finalize results
        self.results.finalize()
        
        # Save results
        self.save_results()
        
        # Print summary
        self.print_summary()
        
        await self.shutdown()
        
        return self.results
    
    def save_results(self) -> None:
        """Save experiment results to files."""
        print("\nSaving results...")
        
        # Save JSON
        json_path = os.path.join(self.results_dir, "raw_results.json")
        self.results.save_json(json_path)
        print(f"  ✓ JSON saved to {json_path}")
        
        # Save CSV (non-warmup only)
        csv_path = os.path.join(self.results_dir, "summary.csv")
        
        # Create filtered results for CSV
        import csv
        non_warmup = self.results.get_non_warmup_measurements()
        if non_warmup:
            fieldnames = ["framework", "journey_id", "run_number", "turn_number", 
                         "latency_ms", "response_length", "timestamp"]
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for m in non_warmup:
                    row = {k: getattr(m, k) for k in fieldnames}
                    writer.writerow(row)
            print(f"  ✓ CSV saved to {csv_path}")
    
    def print_summary(self) -> None:
        """Print experiment summary statistics."""
        non_warmup = self.results.get_non_warmup_measurements()
        stats = compute_statistics(non_warmup)
        
        print("\n" + format_statistics(stats))
        
        # Comparison
        if FRAMEWORK_PARLANT in stats and FRAMEWORK_LANGGRAPH in stats:
            parlant_mean = stats[FRAMEWORK_PARLANT]["mean"]
            langgraph_mean = stats[FRAMEWORK_LANGGRAPH]["mean"]
            diff = parlant_mean - langgraph_mean
            diff_pct = (diff / langgraph_mean) * 100 if langgraph_mean > 0 else 0
            
            print("=" * 60)
            print("COMPARISON")
            print("=" * 60)
            print(f"Mean difference: {diff:+.2f} ms ({diff_pct:+.1f}%)")
            
            if diff > 0:
                print(f"LangGraph is {abs(diff_pct):.1f}% faster on average")
            elif diff < 0:
                print(f"Parlant is {abs(diff_pct):.1f}% faster on average")
            else:
                print("Both frameworks have similar latency")
            print("=" * 60)


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run Parlant vs LangGraph latency comparison experiment"
    )
    parser.add_argument(
        "--runs", type=int, default=EXPERIMENT_CONFIG.runs_per_journey,
        help=f"Number of runs per journey (default: {EXPERIMENT_CONFIG.runs_per_journey})"
    )
    parser.add_argument(
        "--warmup", type=int, default=EXPERIMENT_CONFIG.warmup_runs,
        help=f"Number of warm-up runs (default: {EXPERIMENT_CONFIG.warmup_runs})"
    )
    parser.add_argument(
        "--cooldown", type=float, default=EXPERIMENT_CONFIG.cooldown_seconds,
        help=f"Cooldown between runs in seconds (default: {EXPERIMENT_CONFIG.cooldown_seconds})"
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Use mock bots instead of real API calls"
    )
    parser.add_argument(
        "--output", type=str, default=EXPERIMENT_CONFIG.results_dir,
        help=f"Output directory for results (default: {EXPERIMENT_CONFIG.results_dir})"
    )
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Only validate environment, don't run experiment"
    )
    
    args = parser.parse_args()
    
    # Validate environment
    print("Validating environment...")
    validation = validate_environment()
    
    for key, value in validation["checks"].items():
        status = "✓" if value else "✗"
        print(f"  {status} {key}")
    
    if validation["warnings"]:
        print("\nWarnings:")
        for warning in validation["warnings"]:
            print(f"  ⚠ {warning}")
    
    if args.validate_only:
        return
    
    if not validation["valid"] and not args.mock:
        print("\nEnvironment validation failed. Use --mock for testing without API.")
        sys.exit(1)
    
    # Run experiment
    runner = ExperimentRunner(
        runs_per_journey=args.runs,
        warmup_runs=args.warmup,
        cooldown_seconds=args.cooldown,
        use_mock=args.mock,
        results_dir=args.output,
    )
    
    try:
        await runner.run_experiment()
    except KeyboardInterrupt:
        print("\n\nExperiment interrupted by user.")
        if runner.results and runner.results.measurements:
            print("Saving partial results...")
            runner.results.finalize()
            runner.save_results()
        await runner.shutdown()
        sys.exit(1)
    except Exception as e:
        print(f"\nExperiment failed with error: {e}")
        if runner.results and runner.results.measurements:
            print("Saving partial results...")
            runner.results.finalize()
            runner.save_results()
        await runner.shutdown()
        raise


if __name__ == "__main__":
    asyncio.run(main())
