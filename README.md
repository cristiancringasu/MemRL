# MEMRL — RL-Optimised Long-Term Memory for LLM Agents

Research prototype for learning **what to remember** in an LLM agent, under a storage-cost penalty, using a study → exam paradigm.

> **Paper:** *Learned Memory Gating for LLM Agents via REINFORCE*
> Cristal Cringasu & Adriana Tapus — Autonomous Systems Lab, ENSTA Paris, Institut Polytechnique de Paris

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
git clone <repo-url> && cd MEMRL_Mar2026

# Install (only NumPy needed)
pip install numpy

# Minimal run (uses mock LLM, no API keys needed)
python run_experiment.py --seeds 0 1 2 --episodes 200

# Or as a module
python -m run_experiment --seed 0
```

Results are saved to `results/`:
- `metrics.csv` — per-method, per-seed, per-λ evaluation results
- `learning_curve.csv` — per-episode training metrics for the learned policy
- `config.json` — full configuration used
- `policy_s{seed}_l{lambda}.json` — learned policy weights

## Reproducing Paper Results

The paper results (5 seeds × 6 λ values × 4 methods) are included in `results/paper_mapping/`. To regenerate them from scratch:

```bash
python run_experiment.py \
  --task mapping \
  --seeds 0 1 2 3 4 \
  --lambdas 0.0 0.001 0.005 0.01 0.05 0.5 \
  --episodes 200 \
  --output-dir results/paper_mapping
```

To regenerate plots from existing results:

```bash
python generate_plots.py
```

## Baselines

| Method | Description |
|--------|-------------|
| `store_all` | Store every study item (classic RAG) |
| `store_none` | Store nothing |
| `heuristic_novelty` | Store if novelty > threshold (0.3) |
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
.
├── memory_agent/
│   ├── env.py        — Study/exam environment & task generators
│   ├── memory.py     — Memory store with TF-IDF embeddings & cosine retrieval
│   ├── llm.py        — LLM interface + deterministic MockLLM
│   ├── policy.py     — Write policies: baselines + REINFORCE learned policy
│   └── agent.py      — Orchestrates study → exam with write decisions
├── configs/
│   ├── default.yaml         — Default configuration
│   ├── sweep_budget.yaml    — Budget sweep config
│   └── sweep_lambda.yaml    — Lambda sweep config
├── results/
│   └── paper_mapping/       — Pre-computed paper results (metrics, curves, weights)
├── run_experiment.py        — CLI entry point: training, eval, and sweeps
└── generate_plots.py        — Generates publication figures from results CSVs
```

## Key Results

At λ = 0.01, the learned policy achieves:
- **93.5% exam accuracy** (matching store-all)
- **80% memory reduction** (~86 tokens vs ~443 for store-all)
- **66% higher objective** (J = 0.68 vs 0.41)

## Dependencies

- Python 3.10+
- NumPy (only external dependency)
- No paid APIs required (with MockLLM)

## License

Research prototype — use freely for academic purposes.
