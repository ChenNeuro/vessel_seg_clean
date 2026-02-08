# vessel_seg (clean reboot)

A cleaned-up reboot of `vessel_seg` with a minimal, stable CI baseline.

## What is included

- Core package: `vessel_seg/`
- Scripts: `scripts/`
- Perf tooling: `scripts/perf/`
- Baseline + contract examples:
  - `benchmarks/baseline_normal20.json`
  - `configs/perf_contract.example.json`

## CI design

- `.github/workflows/ci.yml`
  - Runs on GitHub-hosted runner (`ubuntu-latest`)
  - Lint (`ruff`), tests (`pytest`), perf smoke, and compile checks
- `.github/workflows/perf-gate.yml`
  - Manual trigger (`workflow_dispatch`)
  - Optional PR label trigger (`run-perf-gate`)

## Local quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-ci.txt

ruff check scripts/perf tests
pytest -q
python scripts/perf/compare_benchmark.py \
  --baseline benchmarks/baseline_normal20.json \
  --candidate benchmarks/baseline_normal20.json \
  --contract configs/perf_contract.example.json
```
