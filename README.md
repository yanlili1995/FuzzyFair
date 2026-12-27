# Graph-Based Modeling for Intersectional Fairness

This repository implements the experiments in *Graph-Based Modeling for Intersectional Fairness*. It covers three contributions.

- **Task-specific attribute selection** scores the actual input fields against a task vocabulary using frozen MiniLM embeddings, field titles and value descriptions.
- **Intersectional fairness measures** compare groups that differ in exactly one selected attribute. Training outcome contrasts weight the resulting graph edges. W-AEOD (`FE`) measures true positive rate gaps. W-ASPD (`FP`) measures positive prediction rate gaps. Their mean is `J`.
- **FuzzFair** is a postprocessing algorithm. It fits a monotone decision table in one linear program using fuzzy positive membership and constraints on accuracy (ACC) and balanced accuracy (BAC). The federated extension fits a shared table from client counts.

## Quick start

Run the commands from the directory containing `setup.py`. The experiments were tested with Python 3.12 on Linux. The demo generates a small binary classification task in memory and needs no downloads after installation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m fuzzfair demo
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

## Run the paper experiments

Install the additional dependencies for field selection, raw data, all baselines and plotting. On a CPU-only Linux machine, install the CPU build of PyTorch before the extras.

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[paper]"
```

For a short run, inspect the selected fields and train all 12 methods on one Adult split.

```bash
python -m fuzzfair select
python -m fuzzfair central --tasks Adult --seeds 1101 --out runs/adult
```

Run the complete comparison, reuse its score counts for the ablations and sensitivity grid, and run the five-client experiment.

```bash
python -m fuzzfair central
python -m fuzzfair study --counts runs/central/counts
python -m fuzzfair federated
python -m fuzzfair plot
```

The raw-data commands fetch public snapshots from UCI, ProPublica and the U.S. Census Bureau, plus the quantized ONNX version of `all-MiniLM-L6-v2` from Hugging Face. Each download is checked against its SHA-256 digest. The default cache is `data/`. Use `--raw PATH` to change it. If a snapshot changes, check the source before replacing the expected digest. The code archive contains no records, embeddings, model weights or experimental outputs.

### Experimental protocol

| Experiment | Tasks | Splits |
| --- | --- | --- |
| Centralized | Adult, COMPAS, Credit, KDD, Income, Employment, Coverage | Seeds 1101–1110, stratified by group and label |
| Federated | Income, Employment, Coverage | Seeds 4101–4105, split by household within each state |

The centralized ACS tasks use California 2018. The federated simulation uses Michigan, North Carolina, New Jersey, Ohio and Washington in 2019. Each split allocates 50% to training, 25% to calibration and 25% to testing. Feature encoders are fitted on training rows. The reference GBDT uses 100 iterations and learning rate 0.08.

The field cutoff is 0.25. Attribute weights are proportional to the training positive-rate range plus 0.02. Semantic scores enter the product-weight ablation only after selection. The default FuzzFair fit uses 200 bins, membership strength 0.5 and a nominal loss allowance of 0.02 for each accuracy measure. The constraints apply to calibration data. Test losses and individual client losses can exceed the nominal allowance.

The 12 methods are GBDT, RW, FB, FBV, NN, FairDRO, BAMFair, EG, MD plug-in, Odds, MD-G and FuzzFair. The repository contains the study's implementations of the baselines. Calibration chooses candidate mixtures before test evaluation. The federated comparison uses GBDT, Local-FuzzFair, Avg-FuzzFair and Fed-FuzzFair. Each client retains its own scorer. The code simulates count aggregation locally and provides no differential privacy or secure aggregation.

### Outputs

| Path | Contents |
| --- | --- |
| `runs/select/fields.csv` | Field scores, matching concepts and selection decisions |
| `runs/central/seven_tasks.csv` | Per-task, per-split metrics for the main comparison |
| `runs/central/task_mean_sd.csv`, `task_ranks.csv`, `macro.csv` | Split means, sample standard deviations, ranks and equal-task averages |
| `runs/central/history/`, `solvers.csv`, `mixtures.csv` | Training curves, solver diagnostics and calibration choices |
| `runs/central/counts/`, `rules/` | Reusable histograms and fitted score-based rules |
| `runs/central/sampled.csv`, `paired.csv`, `leave_one_out.csv` | Sampled decisions, paired differences and sensitivity to the task mix |
| `runs/study/variants.csv`, `grid.csv`, `tradeoff_pp.csv` | Ablations, 25 settings per split and changes from 2 to 3 percentage points |
| `runs/federated/five_states_*.csv` | Pooled and client results, solver logs and centralized equivalence checks |
| `runs/figures/` | Recreated numerical plots for Figures 4–6 |

Metrics use fractions unless a file explicitly reports percentage points. Lower `FE`, `FP` and `J` are better. Higher `ACC` and `BAC` are better. The default centralized run samples binary decisions 200 times for Odds and FuzzFair. Use `--draws 0` to skip sampling. Use separate `--out` folders for partial runs. Keep `data/`, `runs/`, build artifacts and local environments out of version control.

## Use FuzzFair with your own data

Supply disjoint training, calibration and test arrays. `X` contains numeric or training-encoded predictors, `y` contains binary labels and `A` contains the selected binary group attributes in a consistent column order. Both labels must occur in every training and calibration intersection. Each test group needs at least one positive label.

```python
from fuzzfair import FuzzFair, evaluate

model = FuzzFair(seed=1101, eta=0.5, budget=0.02)
model.fit(X_train, y_train, A_train, X_cal, y_cal, A_cal)
p = model.selection_probability(X_test, A_test)
metrics = evaluate(y_test, p, A_test, model.weights_)
decisions = model.draw(X_test, A_test, seed=1101)
```

`p` is the probability of issuing a positive decision. Use it for the main expected-decision metrics. The test labels enter only the evaluation call. For a new task, supply field descriptions and a reviewed vocabulary to `fuzzfair.select`. The embedding callable must return a unit vector for each phrase. The benchmark vocabularies are illustrative and do not determine the legal status of a field.

## Replay and verification

`--core` runs GBDT, Odds, MD-G and FuzzFair. `--fixed-fields` uses the published field choices and skips MiniLM. It also skips the product-weight ablation when no semantic scores are supplied. `--counts PATH` reads counts generated by a previous run. A full 12-method replay requires the additional candidate outputs stored by the full centralized command.

If the manuscript source package is available, set `CHECKS` to its extracted `checks/` directory. These optional commands need no raw records. The checks directory supports the four score-based methods and the sensitivity study.

```bash
CHECKS=/path/to/checks
python -m fuzzfair central --core --checks "$CHECKS" --out runs/replay
python -m fuzzfair study --checks "$CHECKS" --out runs/replay_study
python -m fuzzfair.verify --checks "$CHECKS" --central runs/replay --study runs/replay_study
```

To verify complete outputs from the raw-data commands, run the following after the four experiments.

```bash
python -m fuzzfair.verify --checks "$CHECKS" --select runs/select --central runs/central --study runs/study --federated runs/federated
```

The verifier compares matching rows before rounding. Its default absolute tolerance is `1e-9`. For the original experiment archive, `--archive PATH` accepts the directory containing `stats/`, `fit_counts/` and `compact/`. This optional path uses archived score histograms and baseline candidates.

### Validation scope

The release checks covered all 130 field scores and all 145 reference GBDT fits from public data. Recalibration from saved model outputs matched 840 centralized rows, 350 graph-objective rows, 140 weight-comparison rows, 1,750 grid settings, 60 pooled rows and 300 client rows within `1e-9`. The complete 12-method raw training path was checked on Adult seed 1101. Later BAMFair candidate histograms differed slightly from the archive on that split. Calibration selected the same 100-update checkpoint and the final metrics matched. CPU libraries and solver tie-breaking can affect exact reproduction.
