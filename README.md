# MEMRL — RL-Optimised Long-Term Memory for LLM Agents

Research prototype for learning **what to remember** in an LLM agent, under a storage cost, using a study → exam paradigm.

## Core Idea

Memory is not "store the whole conversation". It is a **learned policy** over write / skip actions, trained via REINFORCE to maximise:

$$J = \text{ExamScore} - \lambda \cdot \text{MemoryCost}$$

| Component | Description |
|-----------|-------------|
| **Study phase** | Agent sees flashcard-style facts about a brand-new synthetic task |
| **Write policy** | At each study step, decides *store* or *skip* based on novelty, progress, budget |
| **Exam phase** | Memory is frozen; agent retrieves top-k items by similarity and answers questions |
| **Objective** | Accuracy minus λ-weighted storage cost — rewards selective memorisation |

## Quick Start

```bash
# Minimal run (uses mock LLM, no API keys needed)
cd MEMRL_Mar2026
python run_experiment.py --seeds 0 1 2 --episodes 200

# Or as a module
python -m run_experiment --seed 0
```

Results are saved to `results/`:
- `metrics.csv` — per-method, per-seed, per-λ evaluation results
- `learning_curve.csv` — per-episode training metrics for the learned policy
- `config.json` — full configuration used
- `policy_s{seed}_l{lambda}.json` — learned policy weights

## Baselines

| Method | Description |
|--------|-------------|
| `store_all` | Store every study item (classic RAG) |
| `store_none` | Store nothing |
| `heuristic_novelty` | Store if novelty > threshold |
| `learned` | REINFORCE-trained Bernoulli write policy |

## CLI Options

```
--task {mapping,rules}    Task type (default: mapping)
--vocab-size 60           Number of symbols
--n-study 40              Study items per episode
--n-exam 30               Exam questions per episode
--episodes 200            Training episodes
--lambdas 0.0 0.001 0.005 Storage penalty sweep
--seeds 0 1 2             Random seeds
--top-k 5                 Retrieval top-k
--budget BUDGET           Hard memory cap (tokens), optional
--llm mock                LLM backend (mock | openai:model-name)
--output-dir results      Output directory
```

## Task Types

### `mapping` (Task A)
Random synthetic symbol → integer mapping. Exam tests recall, addition, and comparison.

### `rules` (Task B)
Suffix-based rules (e.g., tokens ending in 'ak' get +3). Exam tests both recall and generalisation to unseen symbols.

## Project Structure

```
memory_agent/
  env.py      — Study/exam environment & task generators
  memory.py   — Memory store with TF-IDF embeddings & cosine retrieval
  llm.py      — LLM interface + deterministic MockLLM
  policy.py   — Write policies: baselines + REINFORCE learned policy
  agent.py    — Orchestrates study → exam with write decisions
run_experiment.py — CLI entry point with training, eval, and sweeps
```

## What the Plots Show

With `metrics.csv` you can plot:
- **Accuracy vs Memory Cost** across methods — the learned policy should achieve similar accuracy to store-all with less memory
- **Objective (J) vs λ** — at higher λ, learned policy dominates store-all because it avoids the storage penalty
- **Learning curves** — exam score and memory cost converging over training episodes

## Dependencies

- Python 3.10+
- NumPy (only external dependency)
- No paid APIs required

## License

Research prototype — use freely for academic purposes.
