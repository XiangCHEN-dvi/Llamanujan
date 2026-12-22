# Llamanujan

Llamanujan is a general mathematical-conjecture discovery workflow that combines
symbolic manipulation in SymPy, one round-level LLM research decision,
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

1. parse the current population into SymPy expressions and check variable declarations;
2. execute applicable numerical experiments;
3. run the previous round's local symbolic and structural-search plans;
4. send the accumulated evidence to one LLM call;
5. assess the current population and propose several falsifiable successors;
6. retain selected conjectures for the next population;
7. archive a conjecture only when correctness, novelty, simplicity, and value all meet
   the Notebook threshold.

Local symbolic manipulations are recorded as evidence rather than new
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
uv sync
```

The Python environment includes SymPy and mpmath. To exercise the complete local
search on the seed without a model or API key, run the following from the project root.

```bash
uv run python -c 'from llamanujan import build_ramanujan_constant_engine, ramanujan_constant_seed
engine = build_ramanujan_constant_engine("notebooks/sympy_conjectures.json", llm=None)
report = engine.discover([ramanujan_constant_seed()])
print(report.numerical_evidence[0].status)'
```

## Symbolic claims and tests

The director supplies JSON. Both search and experiments use the same restricted
expression parser. For example, this equation fails at n = 1.

```python
from llamanujan import Binder, Conjecture, Equation, SympyEvaluator

claim = Conjecture(Equation("halves", "n//2", "n/2", (Binder("n", "natural"),)))
assert claim.validate().status == "validated"
evidence = SympyEvaluator().evaluate(claim)
assert dict(evidence.counterexample) == {"n": "1"}
```

- Use `Equation` and `Proposition` for `exact_finite` tests. Use `Approximation`
  for `real_approximation`, which checks `Abs(lhs - rhs) < tolerance` at the requested
  decimal precision and again at 20 and 40 additional digits.
- Declare each variable as `natural`, `integer`, `rational`, `real` or `boolean`.
  Use `**` for powers, `/` for exact division, `//` for floor division and `==`
  for equality in predicates. The parser accepts a subset of SymPy functions
  including `exp`, `sqrt`, `log`, `Abs`, `factorial`, `binomial` and `fibonacci`.
  It rejects undeclared names, attribute access and arbitrary calls.
- Supply up to 64 assignments in `experiment.parameters.samples`, e.g.
  `[{"x":"1/3"}]`. Otherwise the evaluator looks for explicit equalities in
  assumptions, then uses a small grid for discrete domains. Real variables
  require explicit assignments or equality witnesses.
- `validated` means a supported symbolic statement was constructed. `tested`
  records finite numerical support. Neither status proves a conjecture.
  No applicable samples or unresolved checks yield `inconclusive`.
- New notebook files use schema version 3 and language `sympy`. Choose a fresh
  path for new runs. Older archives cannot be appended to or used as seeds.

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
uv run python -m unittest discover -s tests
```
