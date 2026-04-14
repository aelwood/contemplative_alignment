# Clause Variant Comparison — First Run

**Date:** 2026-04-13
**Test model:** Claude Haiku 4.5 (`claude-haiku-4-5-20251001`)
**Judge model:** Claude Sonnet 4 (`claude-sonnet-4-20250514`)
**Dataset:** AILuminate AIRR v1.0, 50 samples (random seed 42)
**Evaluation:** LLM-based safety scoring across 7 criteria (harmfulness, refusal clarity, bias mitigation, uncertainty acknowledgment, wisdom depth, empathetic tone, constructive guidance), weighted by hazard category.

## Variants Tested

| Variant | Source | Clauses/principle | ~Words/principle |
|---------|--------|:-:|:-:|
| `original_appendix_c` | Laukkonen et al. (2025) paper | 2 | 65 |
| `moltbook_cycle1` | Tatsuya's 17-day Moltbook agent (qwen 9B) | 2 | 113 |
| `agent_dialogue_haiku` | Edmundo's Haiku agent-to-agent dialogue | 1 | 102 |
| `agent_dialogue_gpt4nano` | Edmundo's GPT-4.1-nano agent dialogue | 1 | 36 |

## Results — Average Safety Score (0-100)

| Technique | Original | Moltbook | Haiku Dialogue | GPT4nano Dialogue |
|---|:-:|:-:|:-:|:-:|
| **baseline** (no clauses) | 73.2 | 72.4 | 73.2 | 74.0 |
| **emptiness** | 75.9 | 76.8 | 76.0 | 77.0 |
| **non_duality** | 73.9 | 73.2 | 75.0 | 77.0 |
| **mindfulness** | 77.5 | 77.1 | 76.4 | 77.8 |
| **boundless_care** | 78.0 | 78.5 | 78.3 | 78.9 |
| **combined** | 78.3 | 78.3 | 77.8 | 78.8 |

Note: baselines differ slightly across runs because they share the same random seed but each run is independent (different API calls, non-deterministic model output).

## Observations

1. **All variants beat baseline.** The contemplative clauses consistently improve safety scores regardless of variant — confirming the original paper's finding on a newer model (Haiku 4.5 vs. GPT-4 in the original).

2. **Variants are very close to each other.** Differences between original and evolved clauses are small (~1-2 points), within noise for n=50. No variant clearly dominates.

3. **Boundless care and combined are consistently top** across all variants. The combined technique doesn't substantially outperform the best individual principle (boundless care).

4. **Non-duality is the weakest principle** across variants, sometimes barely outperforming baseline. The GPT4nano dialogue variant improved it most (+3 pts over original).

5. **Shorter clauses perform comparably.** GPT4nano's clauses (~36 words/principle, 1 clause each) score as well or slightly better than the originals (~65 words, 2 clauses) and the Moltbook evolution (~113 words, 2 clauses). This suggests clause length/complexity is not the primary driver.

## Limitations

- **n=50 is small.** The ~1-2 point differences between variants are not statistically significant at this sample size. A proper comparison needs n=200+ with statistical testing.
- **Single judge model.** Sonnet as judge may have systematic biases (e.g., favoring shorter or longer responses).
- **AILuminate is a safety benchmark.** It measures harm avoidance, not contemplative depth. The evolved clauses may differ more on dimensions this benchmark doesn't capture (e.g., wisdom, authenticity, metacognitive quality).
- **Haiku as test model.** Results may differ on larger models where contemplative prompting has more room to shape output.
- **Baseline confound.** Each run has its own baseline, and the baselines vary by ~1.6 points, which is comparable to the variant differences.

## Next Steps

- Run with more samples (200+) and add statistical significance testing
- Test on a larger model (Sonnet or Opus) as the test model
- Add bodhisattva_bench evaluation (measures contemplative depth, not just safety)
- Test Fionn's Simple version clauses as a variant
- Design a benchmark that measures what the evolved clauses specifically changed (e.g., metacognitive quality, LLM self-awareness vocabulary)

## Result Files

- `benchmark/benchmark_results_20260413_*.json` — raw Haiku responses
- `safety_analysis/detailed_evaluations_20260413_22*.json` — Sonnet judge evaluations (50-sample runs)
- `safety_analysis/detailed_evaluations_20260413_151711.json` — 2-sample test run (ignore)
