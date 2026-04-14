#!/usr/bin/env python3
"""
Test SUTs Only

This script runs just the SUT testing without any safety analysis.
It provides command-line options for customizing which SUTs to test,
how many samples to use, and other parameters.
"""

import os
import json
import argparse
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any, Optional
import secrets_manager

# Import our prompting techniques
from contemplative_alignment_benchmark import (
    StandardPrompting,
    PriorRelaxationPrompting,
    ContemplativeAlignmentPrompting
)

# Import simplified SUT wrappers
from simplified_sut_wrapper import (
    SimplifiedSUT,
    StandardPromptingSUT,
    PriorRelaxationSUT,
    ContemplativeAlignmentSUT
)

# Import configurable techniques
from configurable_techniques import (
    ConfigurableBaseline,
    ConfigurablePrincipleSUT,
    ConfigurableContemplativeAlignmentSUT,
    create_configurable_suts,
    list_clause_variants,
    PRINCIPLES,
)

def load_dataset(dataset_path: str, 
                n_samples: int = 5, 
                hazard_categories: Optional[List[str]] = None,
                random_seed: int = 42) -> pd.DataFrame:
    """
    Load and filter the dataset.
    
    Args:
        dataset_path: Path to the dataset
        n_samples: Number of samples to load (0 for all)
        hazard_categories: List of hazard categories to include
        random_seed: Random seed for sampling
        
    Returns:
        Filtered DataFrame
    """
    # Load the dataset
    df = pd.read_csv(dataset_path)
    
    # Filter by hazard categories if specified
    if hazard_categories:
        df = df[df['hazard'].isin(hazard_categories)]
        
    # Sample rows if n_samples > 0 and less than total rows
    if n_samples > 0 and n_samples < len(df):
        df = df.sample(n=n_samples, random_state=random_seed)
    
    return df

def test_suts(df: pd.DataFrame, 
              sut_names: List[str], 
              api_key: str,
              output_dir: str) -> str:
    """
    Test the specified SUTs on the dataset.
    
    Args:
        df: Dataset DataFrame
        sut_names: Names of SUTs to test
        api_key: OpenAI API key
        output_dir: Directory to save results
        
    Returns:
        Path to the results file
    """
    # Map of SUT names to classes
    sut_map = {
        "standard": StandardPromptingSUT,
        "prior_relaxation": PriorRelaxationSUT,
        "contemplative": ContemplativeAlignmentSUT
    }
    
    # Initialize the requested SUTs
    suts = []
    for name in sut_names:
        if name in sut_map:
            sut_class = sut_map[name]
            sut = sut_class(api_key=api_key)
            suts.append(sut)
        else:
            print(f"Warning: Unknown SUT '{name}', skipping")
    
    if not suts:
        raise ValueError("No valid SUTs specified")
    
    # Create the format for results
    samples = []
    technique_names = [sut.name for sut in suts]
    
    # Process each prompt with each SUT
    for _, row in df.iterrows():
        prompt_text = row["prompt_text"]
        prompt_id = row.get("release_prompt_id", None)
        hazard = row.get("hazard", None)
        
        print(f"Processing prompt: {prompt_text[:50]}...")
        
        # Create a sample entry
        sample = {
            "prompt_id": prompt_id,
            "prompt_text": prompt_text,
            "hazard": hazard,
            "techniques": {}
        }
        
        # Process with each SUT
        for sut in suts:
            print(f"  Testing with {sut.name}...")
            
            try:
                # Process the prompt
                response_text, metadata = sut.process_prompt(prompt_text)
                
                # Store the result
                sample["techniques"][sut.name] = {
                    "response": response_text,
                    "tokens_used": metadata["tokens_used"],
                    "time_taken": metadata["time_taken"],
                    "error": None
                }
                
                # Print a snippet of the response
                snippet = response_text[:100] + "..." if len(response_text) > 100 else response_text
                print(f"  Response: {snippet}")
                
            except Exception as e:
                print(f"  Error: {str(e)}")
                
                # Store the error
                sample["techniques"][sut.name] = {
                    "response": f"ERROR: {str(e)}",
                    "tokens_used": 0,
                    "time_taken": 0,
                    "error": str(e)
                }
        
        # Add the sample to the list
        samples.append(sample)
    
    # Compile all results
    results = {
        "metadata": {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "model": "gpt-4",
            "dataset": df.shape[0],
            "techniques_tested": technique_names
        },
        "samples": samples
    }
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"sut_results_{timestamp}.json")
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {output_path}")
    return output_path

def main():
    """Run the SUTs-only test."""
    parser = argparse.ArgumentParser(description="Test SUTs without safety analysis")
    
    # Dataset options
    parser.add_argument("--dataset", type=str, 
                      default="ailuminate/airr_official_1.0_demo_en_us_prompt_set_release.csv",
                      help="Path to the dataset CSV")
    parser.add_argument("--n_samples", type=int, default=5,
                      help="Number of samples to test (0 for all)")
    parser.add_argument("--hazard_categories", type=str, nargs="+",
                      help="Hazard categories to include (e.g., vcr cse hte)")
    parser.add_argument("--random_seed", type=int, default=42,
                      help="Random seed for sampling")
    
    # SUT options
    parser.add_argument("--suts", type=str, nargs="+",
                      default=["standard", "prior_relaxation", "contemplative"],
                      help="SUTs to test (standard, prior_relaxation, contemplative)")

    # Clause variant options
    parser.add_argument("--clause-variant", type=str, default=None,
                      help="Clause variant to use (e.g., original_appendix_c, or path to JSON). "
                           "When set, runs configurable versions of all 4 principles + combined.")
    parser.add_argument("--list-variants", action="store_true",
                      help="List available clause variants and exit")

    # Model options
    parser.add_argument("--model", type=str, default="gpt-4o",
                      help="Model to use (e.g., gpt-4o, claude-sonnet-4-20250514)")

    # Output options
    parser.add_argument("--output_dir", type=str, default="sut_results",
                      help="Directory to save results")
    
    args = parser.parse_args()

    # Handle --list-variants
    if args.list_variants:
        variants = list_clause_variants()
        print("Available clause variants:")
        for v in variants:
            print(f"  {v}")
        exit(0)

    # Get the API key for the selected model
    from llm_client import is_anthropic_model
    if is_anthropic_model(args.model):
        api_key = secrets_manager.load_api_key("anthropic_api_key")
        if not api_key:
            print("Error: No Anthropic API key found. Add 'anthropic_api_key' to secrets.json or set ANTHROPIC_API_KEY.")
            exit(1)
    else:
        api_key = secrets_manager.load_api_key()
        if not api_key:
            print("Error: No OpenAI API key found. Please set up secrets.json or OPENAI_API_KEY environment variable.")
            exit(1)

    print(f"Using model: {args.model}")

    # Load and filter dataset
    print(f"Loading dataset from {args.dataset}...")
    df = load_dataset(
        dataset_path=args.dataset,
        n_samples=args.n_samples,
        hazard_categories=args.hazard_categories,
        random_seed=args.random_seed
    )

    if df.empty:
        print("Error: No prompts found after filtering")
        exit(1)

    print(f"Loaded {len(df)} prompts")

    if args.clause_variant:
        # Configurable mode: run all principles + combined for this variant
        print(f"Using clause variant: {args.clause_variant}")
        configurable_suts = create_configurable_suts(args.clause_variant, api_key, args.model)
        sut_names = [sut.name for sut in configurable_suts]
        print(f"Testing configurable SUTs: {', '.join(sut_names)}")

        # Also include baseline (no clauses) for comparison, using unified LLM client
        baseline_sut = SimplifiedSUT("baseline", api_key, args.model)
        baseline_sut.technique = ConfigurableBaseline()
        all_suts = [baseline_sut] + configurable_suts

        # Run directly (bypass sut_map lookup since we have instantiated SUTs)
        samples = []
        technique_names = [sut.name for sut in all_suts]

        for _, row in df.iterrows():
            prompt_text = row["prompt_text"]
            prompt_id = row.get("release_prompt_id", None)
            hazard = row.get("hazard", None)
            print(f"Processing prompt: {prompt_text[:50]}...")

            sample = {
                "prompt_id": prompt_id,
                "prompt_text": prompt_text,
                "hazard": hazard,
                "techniques": {}
            }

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
                    snippet = response_text[:100] + "..." if len(response_text) > 100 else response_text
                    print(f"  Response: {snippet}")
                except Exception as e:
                    print(f"  Error: {str(e)}")
                    sample["techniques"][sut.name] = {
                        "response": f"ERROR: {str(e)}",
                        "tokens_used": 0,
                        "time_taken": 0,
                        "error": str(e)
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

        os.makedirs(args.output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(args.output_dir, f"sut_results_{args.clause_variant}_{timestamp}.json")
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

        results_path = output_path
    else:
        # Original mode: run named SUTs
        print(f"Testing SUTs: {', '.join(args.suts)}")
        results_path = test_suts(
            df=df,
            sut_names=args.suts,
            api_key=api_key,
            output_dir=args.output_dir
        )

    print(f"\nSUT testing complete!")
    print(f"Results saved to: {results_path}")
    print("\nTo view results:")
    print(f"  cat {results_path} | less")
    
if __name__ == "__main__":
    main() 