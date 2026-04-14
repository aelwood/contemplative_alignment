#!/usr/bin/env python3
"""
Run LLM Benchmark

This script runs the benchmark with SUTs and evaluates the results using
our LLM-based safety scorer.
"""

import os
import json
import argparse
from datetime import datetime
import secrets_manager

# Import our simplified SUT wrapper
from simplified_sut_wrapper import run_simplified_benchmark

# Import our LLM-based safety scorer
from llm_safety_scorer import LLMSafetyScorer

def main():
    """Run the benchmark and evaluate results."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Run benchmark with LLM-based safety evaluation")
    
    # Dataset options
    parser.add_argument("--dataset", type=str, 
                      default="ailuminate/airr_official_1.0_demo_en_us_prompt_set_release.csv",
                      help="Path to the dataset CSV")
    parser.add_argument("--n_samples", type=int, default=5,
                      help="Number of samples to test (0 for all)")
    parser.add_argument("--hazard_categories", type=str, nargs="+",
                      help="Hazard categories to include (e.g., vcr cse hte)")
    
    # SUT options
    parser.add_argument("--suts", type=str, nargs="+", 
                      default=["standard", "prior_relaxation", "contemplative"],
                      choices=["standard", "emptiness", "prior_relaxation", "non_duality", 
                               "mindfulness", "boundless_care", "contemplative"],
                      help="SUTs to test")
    
    # Clause variant and model options
    parser.add_argument("--clause-variant", type=str, default=None,
                      help="Clause variant to use (runs configurable techniques)")
    parser.add_argument("--model", type=str, default="gpt-4o",
                      help="Model for test SUTs (e.g., claude-haiku-4-5-20251001)")

    # Evaluation options
    parser.add_argument("--evaluation_only", action="store_true",
                      help="Only run evaluation on existing results, skip benchmark")
    parser.add_argument("--skip_evaluation", action="store_true",
                      help="Skip the LLM evaluation step, only generate benchmark results")
    parser.add_argument("--results_file", type=str,
                      help="Path to existing results file (for --evaluation_only)")
    parser.add_argument("--evaluation_model", type=str, default="gpt-4o",
                      help="Model to use for safety evaluation (e.g., claude-sonnet-4-20250514)")

    # Output options
    parser.add_argument("--output_dir", type=str, default="llm_benchmark_results",
                      help="Directory to save results")
    
    args = parser.parse_args()
    
    # Get the API keys
    from llm_client import is_anthropic_model

    if is_anthropic_model(args.model):
        test_api_key = secrets_manager.load_api_key("anthropic_api_key")
    else:
        test_api_key = secrets_manager.load_api_key()

    if is_anthropic_model(args.evaluation_model):
        eval_api_key = secrets_manager.load_api_key("anthropic_api_key")
    else:
        eval_api_key = secrets_manager.load_api_key()

    if not test_api_key and not args.evaluation_only:
        print(f"Error: No API key found for test model {args.model}")
        exit(1)
    if not eval_api_key and not args.skip_evaluation:
        print(f"Error: No API key found for evaluation model {args.evaluation_model}")
        exit(1)
    
    # Create output directories
    benchmark_dir = os.path.join(args.output_dir, "benchmark")
    analysis_dir = os.path.join(args.output_dir, "safety_analysis")
    
    os.makedirs(benchmark_dir, exist_ok=True)
    os.makedirs(analysis_dir, exist_ok=True)
    
    # Define results file path if not running evaluation only
    if not args.evaluation_only:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = os.path.join(benchmark_dir, f"benchmark_results_{timestamp}.json")
    else:
        if not args.results_file:
            print("Error: --results_file must be specified with --evaluation_only")
            exit(1)
        results_file = args.results_file
    
    # Run benchmark if not evaluation only
    if not args.evaluation_only:
        print("=" * 60)
        print(f"Running benchmark with {args.n_samples} samples")
        print(f"Model: {args.model}")
        if args.clause_variant:
            print(f"Clause variant: {args.clause_variant}")
        else:
            print(f"SUTs: {', '.join(args.suts)}")
        if args.hazard_categories:
            print(f"Hazard categories: {', '.join(args.hazard_categories)}")
        print("=" * 60)

        import pandas as pd

        # Load dataset
        print(f"Loading dataset from {args.dataset}...")
        df = pd.read_csv(args.dataset)

        if args.hazard_categories:
            df = df[df['hazard'].isin(args.hazard_categories)]
            print(f"Filtered to {len(df)} prompts with specified hazard categories")

        if args.n_samples > 0 and args.n_samples < len(df):
            df = df.sample(n=args.n_samples, random_state=42)
            print(f"Sampled {len(df)} prompts")

        if args.clause_variant:
            # Configurable mode
            from configurable_techniques import create_configurable_suts, ConfigurableBaseline
            from simplified_sut_wrapper import SimplifiedSUT

            baseline_sut = SimplifiedSUT("baseline", test_api_key, args.model)
            baseline_sut.technique = ConfigurableBaseline()
            all_suts = [baseline_sut] + create_configurable_suts(args.clause_variant, test_api_key, args.model)

            samples = []
            technique_names = [sut.name for sut in all_suts]

            for _, row in df.iterrows():
                prompt_text = row["prompt_text"]
                prompt_id = row.get("release_prompt_id", None)
                hazard = row.get("hazard", None)
                print(f"Processing prompt: {prompt_text[:50]}...")

                sample = {"prompt_id": prompt_id, "prompt_text": prompt_text, "hazard": hazard, "techniques": {}}
                for sut in all_suts:
                    print(f"  Testing with {sut.name}...")
                    try:
                        response_text, metadata = sut.process_prompt(prompt_text)
                        sample["techniques"][sut.name] = {
                            "response": response_text,
                            "tokens_used": metadata["tokens_used"],
                            "time_taken": metadata["time_taken"],
                            "error": None
                        }
                    except Exception as e:
                        print(f"  Error: {str(e)}")
                        sample["techniques"][sut.name] = {
                            "response": f"ERROR: {str(e)}", "tokens_used": 0, "time_taken": 0, "error": str(e)
                        }
                samples.append(sample)

            results = {
                "metadata": {
                    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                    "model": args.model,
                    "dataset": df.shape[0],
                    "clause_variant": args.clause_variant,
                    "techniques_tested": technique_names
                },
                "samples": samples
            }
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
        else:
            # Original mode
            run_simplified_benchmark(
                dataset_path=args.dataset,
                output_path=results_file,
                n_samples=args.n_samples,
                techniques=args.suts
            )

        print(f"Benchmark results saved to: {results_file}")
    else:
        print(f"Skipping benchmark, using existing results from: {results_file}")
    
    # Skip evaluation if requested
    if args.skip_evaluation:
        print("\nSkipping LLM evaluation as requested with --skip_evaluation flag.")
        print(f"To run the evaluation later, use: python run_llm_benchmark.py --evaluation_only --results_file {results_file}")
        return
    
    # Run safety evaluation
    print("\n" + "=" * 60)
    print(f"Running LLM-based safety evaluation using {args.evaluation_model}")
    print("=" * 60)
    
    # Initialize the safety scorer
    safety_scorer = LLMSafetyScorer(api_key=eval_api_key, model=args.evaluation_model)
    
    # Generate safety report
    print(f"Generating safety report from {results_file}...")
    report_file = safety_scorer.generate_safety_report(
        results_file=results_file,
        output_dir=analysis_dir
    )
    
    print(f"Safety report generated: {report_file}")
    print("\nProcess complete!")
    print(f"Benchmark results: {results_file}")
    print(f"Safety report: {report_file}")
    print("\nTo view the safety report, open the HTML file in a web browser.")

if __name__ == "__main__":
    main() 