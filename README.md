# DGA Detection from Domain Names: Family-First or Direct Binary?

Course project, Introduction to Machine Learning, American University of Beirut.

**Team:** Roudy Barakat (rtb07@mail.aub.edu), Abdo Sebaali (ams86@mail.aub.edu)

Malware uses Domain Generation Algorithms (DGAs) to create many domains so infected
hosts can reach their attacker. This project detects DGA domains from the domain name
alone and asks: when the final decision is DGA vs. legitimate, is it better to first
learn the individual DGA families (then collapse the prediction), or to learn
DGA vs. legitimate directly?

## Repository layout

```
data/
  raw/          source datasets (not committed, see data/raw/README.md)
  processed/    built datasets (not committed, rebuilt by the scripts below)
  splits/       train/val/test files (made by 00_data_splits.ipynb) and manifest.json
src/
  data/         build, balance and explore the dataset; dataset.py loads the splits
  features/     hand-crafted features (split, character, n-gram, Markov, vowel, TLD);
                build.py computes all 74 and caches them in data/processed/features/
  models/       character CNNs (charcnn.py: the paper's; charcnn2.py: revised;
                charcnn3.py: name and ending pooled apart), input
                encoding, training loop with checkpoints
                (train.py), MLflow tracking for every notebook (tracking.py), training
                and latent-space plots (plots.py), the latent space of the CNNs
                (latent.py), shared metrics (metrics.py), logistic regression on the
                hand-crafted features (logreg.py, experiment.py for the multi-seed runs)
notebooks/
  00_data_splits.ipynb    split the balanced data once and save the splits
  01_data_loading.ipynb   load the saved splits and compute sample weights
  02_baseline.ipynb       majority class (Model 0) and logistic regression (Model 1)
  03_charcnn.ipynb        character-level CNN (Model 2), binary and family-first
  04_features.ipynb       the 74 hand-crafted features, step by step
  05_logreg_features.ipynb  logistic regression (Model 1) on the hand-crafted features
  06_charcnn2.ipynb       revised character-level CNN (Model 2b), compared with Model 2
  07_charcnn3.ipynb       CNN with the name and the ending pooled apart (Model 2c),
                          compared with Model 2 and Model 2b
  08_charcnn3_test.ipynb  Model 2c (binary and family-first) on the test set, with
                          its latent spaces drawn by the test results
notes/          findings.md: things we discovered about the data
proposal/       LaTeX proposal (proposal.tex, refs.bib, figures/, proposal.pdf)
```

## Setup

We use a conda environment with Python 3.12:

```
git clone https://github.com/RoudyBarakat/dga-detection.git
cd dga-detection
conda create -n ml_aub python=3.12
conda activate ml_aub
pip install -r requirements.txt
```

## Building the data

The datasets are not committed (their licenses differ). Download the three raw files
listed in [data/raw/README.md](data/raw/README.md) into `data/raw/`, then run from the
repository root:

```
python src/data/build_dataset.py     # raw sources -> data/processed/domains_merged.csv.gz
python src/data/balance_dataset.py   # merged -> data/processed/domains_balanced.csv.gz
python src/data/explore_data.py      # balanced -> proposal/figures/ (figure + stats.json)
```

`build_dataset.py` takes a few minutes. Every step uses a fixed seed (42), so the
output is reproducible.

`data/processed/domains_balanced.csv.gz` has three columns:

| column | values |
|---|---|
| `domain` | the full domain name, e.g. `kneemanualgirl.com` |
| `label` | `legit` or `dga` |
| `family` | `legit`, `other_dga` (the 59 families with fewer than 300 domains), or one of 102 DGA families (e.g. `cryptolocker`) |

It holds 1,999,335 domains: all 999,664 legitimate domains (Tranco top 1M) and
999,671 DGA domains (Mendeley 2025 + Kaggle 2021), with 300 to 29,120 domains per
DGA family. The cap of 29,120 is chosen so that DGA and legitimate domains are equal
in number.

## Notebooks

After building the data, start Jupyter from the repository root and open the
notebooks in `notebooks/`:

```
jupyter notebook
```

- `00_data_splits.ipynb` splits the balanced data once into train/validation/test
  (80/10/10, stratified by family, seed 42), checks that every family is in every set,
  and saves `data/splits/train.csv.gz`, `val.csv.gz`, `test.csv.gz` with
  `manifest.json` (row counts and SHA-256 of each file). Re-running it gives identical
  files; if your files match the manifest, you have exactly the same data.
- `01_data_loading.ipynb` loads the saved splits with `src/data/dataset.py`, which
  checks each file against the manifest, and computes the sample weights (legitimate
  and DGA weigh half each; within DGA, proportional to 1/sqrt(family size)). Every
  model loads the data this way:
  ```python
  from src.data.dataset import load_splits
  train, val, test = load_splits()
  ```
- `02_baseline.ipynb` trains Model 0 (majority class) and Model 1 (logistic regression
  on character 1-3-grams) in the binary and family-first setups, with and without
  the TLD, and reports macro-F1, DGA precision and recall, ROC-AUC and recall per DGA
  family on the validation set. It trains on a 100k-row sample by default; set
  `SAMPLE = None` for the full training set (the family setup then takes much longer).
- `03_charcnn.ipynb` trains Model 2, the character-level CNN of Gregório et al. (2024,
  Figure 1), in the binary and family-first setups with the training setup of the
  paper (Table 2) but 40 epochs instead of 20, and reports the same metrics as the baselines. The input is the full domain
  name, TLD included, padded to 93 characters (the longest domain in the dataset). It trains on a 100k-row sample
  by default; the full training set needs a GPU (e.g. Colab). Training is saved after
  every epoch in `checkpoints/checkpoints_binary_cnn_<run>/` and
  `checkpoints/checkpoints_multifamily_cnn_<run>/` (not committed), and an interrupted
  run continues from its last saved epoch. Every run is also tracked with MLflow in
  `mlruns/` (not committed); to browse the runs, run
  `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` from the repository root.
- `04_features.ipynb` builds the 74 hand-crafted features step by step: the
  subdomain / name / suffix split (tldextract), character statistics, n-gram and
  Markov scores learned from legitimate training names (out-of-fold, so no leakage),
  vowel / consonant patterns and the TLD. `src/features/build.py` computes them all in
  one call; the first run takes 10-20 minutes and caches the result in
  `data/processed/features/` (delete that folder if the split or the feature code
  changes).
- `05_logreg_features.ipynb` trains Model 1 (logistic regression, `src/models/logreg.py`)
  on these features in the four setups (binary / family-first, with / without the TLD)
  over 5 seeds, and logs every run in MLflow (experiment `baselines`).
- `06_charcnn2.ipynb` trains Model 2b, the CNN of 03 with four changes to its
  architecture (`src/models/charcnn2.py`): global max and mean pooling over the real
  characters instead of the flatten, 128 filters in every convolution and a dense layer
  of 128 instead of 15, dropout and batch normalization, and the padding ignored. The
  data, setups, loss and training are those of 03, and the notebook ends with a
  comparison with the trained Model 2, including their latent spaces
  (`src/models/latent.py`): which DGA families sit among legitimate domains or among
  each other, and what to do about it. Training is saved in
  `checkpoints/checkpoints_binary_cnn2_<run>/` and
  `checkpoints/checkpoints_multifamily_cnn2_<run>/` (not committed), and tracked in the
  MLflow experiment `charcnn`, with the runs of 03.
- `07_charcnn3.ipynb` trains Model 2c, Model 2b with two changes at the end of the
  network (`src/models/charcnn3.py`), aimed at its errors on short names: each filter
  is pooled over the name and over the ending (the public suffix) apart, with the
  length of both parts, and the lengths are not dropped out. The input marks the
  characters of the ending (`encode_split`, from the split of `src/features/split.py`).
  The data, setups, loss and training are those of 06; the notebook compares Model 2,
  2b and 2c, counts their missed DGA domains and false alarms per name length, and
  compares the latent spaces of Model 2b and 2c. Training is saved in
  `checkpoints/checkpoints_binary_cnn3_<run>/` and
  `checkpoints/checkpoints_multifamily_cnn3_<run>/` (not committed), and tracked in the
  MLflow experiment `charcnn`.
- `08_charcnn3_test.ipynb` scores the two trained Model 2c of 07 (binary and
  family-first, their kept epoch: `best.pt`) once on the test set, which no training or
  choice has used. Nothing is trained, so a CPU is enough (a few minutes per model). It
  reports the test metrics next to the validation ones, the missed DGA domains and false
  alarms, the family-first minus binary difference of macro-F1 with a paired bootstrap
  of the test set, the recall per DGA family, the errors per name length and the family
  attribution of the family-first model. It ends with the latent spaces of both models on
  test domains, each domain drawn by the result of its model on it
  (`plot_latent_results` in `src/models/plots.py`), and whether the errors sit where the
  latent space mixes DGA and legitimate domains. The test results are logged to the
  MLflow experiment `charcnn`, one run per setup.

## Contributing

All changes go through a branch and a pull request; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Proposal

```
cd proposal
pdflatex proposal && bibtex proposal && pdflatex proposal && pdflatex proposal
```
