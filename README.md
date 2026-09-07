# Llamanujan

Llamanujan is a general mathematical-conjecture discovery workflow that combines
formal representation and validation in Lean, one round-level LLM research decision,
and high-volume local symbolic and numerical experiments.

The current experiment starts from

\[
e^{\pi\sqrt{163}} \approx 640320^3+744,
\]

but the discovery engine, conjecture patterns, selection rules, and tool interfaces do
not prescribe a destination or a mathematical domain. The expression above is supplied
only by the experiment profile.

## Workflow

Each round performs the following sequence:

1. elaborate the current Lean conjecture population;
2. execute applicable numerical experiments;
3. run the previous round's local symbolic and structural-search plans;
4. send the accumulated evidence to one LLM call;
5. assess the current population and propose several falsifiable successors;
6. retain selected conjectures for the next population;
7. archive a conjecture only when correctness, novelty, simplicity, and value all meet
   the Notebook threshold.

Proof-preserving symbolic manipulations are recorded as evidence rather than new
conjectures. Non-test successors must select a conjecture pattern, explain what new
mathematical content they assert, and state how they can be falsified.

## Mathematical tool plugins

Local capabilities are composed through `MathematicalToolLibrary`. A plugin may provide
conjecture patterns, structural research operators, or experiment handlers without
modifying the discovery engine.

The default library currently contains:

- exact sequence, formal-series, recurrence, differential-equation, generating-function,
  PSLQ, hypergeometric, bound, and generalized continued-fraction searches;
- exact partition-sequence congruence scans with a disjoint holdout region;
- exact periodic continued-fraction scans for quadratic-surd families, including affine
  period-law discovery and unseen-value verification.

The last two capabilities were retained from the former standalone domain engines and
converted into model-selectable research operators. The standalone partition,
continued-fraction, Heegner, and modular-frontier workflows and their separate data
models were removed.

## Installation

```bash
cd /Users/xiangchen/Projects/Llamanujan
uv sync
```

Lean and Mathlib are managed by the project under `formal/`. Verify the environment with:

```bash
cd /Users/xiangchen/Projects/Llamanujan/formal
lake env lean --version
```

## LLM configuration

Copy `.env.example` to `.env`, then configure an OpenAI-compatible endpoint:

```bash
LLAMANUJAN_LLM_BASE_URL=https://example.com/v1
LLAMANUJAN_LLM_API_KEY=...
LLAMANUJAN_LLM_MODEL=...
LLAMANUJAN_LLM_TIMEOUT=1800
LLAMANUJAN_LLM_ENABLE_THINKING=true
LLAMANUJAN_LLM_REASONING_EFFORT=high
```

Named profiles use `LLAMANUJAN_LLM_PROFILE_<NORMALIZED_NAME>_*` variables and can be
selected with `--llm-profile`.

## Run the current experiment

```bash
cd /Users/xiangchen/Projects/Llamanujan
set -a
source .env
set +a
uv run llamanujan --generations 5 --precision 100 \
  --result-dir experiments/my-run
```

Each run directory receives timestamped logs, an append-only event stream, one JSON
snapshot per completed round, the final report, and the high-quality Notebook archive.
An interrupted run keeps every artifact written by earlier completed operations.

For an explicit script entry point, use:

```bash
uv run python scripts/trace_seeded_cycle.py --generations 5 \
  --result-dir experiments/my-run
```

## Tests

```bash
cd /Users/xiangchen/Projects/Llamanujan
uv run python -m unittest discover -s tests
```
