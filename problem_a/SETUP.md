# Problem A Setup

Requires Python 3.10+ with `numpy`, `pandas`, `scikit-learn`, and `joblib`.

## Install
```bash
pip install -r requirements.txt
```

### Offline Linux Install (via pre-downloaded wheelhouse)
On an internet-connected machine for the target Linux platform:
```bash
pip download -r requirements.txt -d ./wheels
```
On the offline Linux host:
```bash
python3 -m venv .venv
.venv/bin/pip install --no-index --find-links=./wheels -r requirements.txt
```

## Run (offline, 1 CPU core, <90s)
```bash
chmod +x run.sh
./run.sh register_a.csv register_b.csv matches.csv
```

## Optional: Re-train Model Locally
If the target environment runs a different `scikit-learn` major/minor version than the serialized `model.joblib`, regenerate it locally in ~23s:
```bash
python3 train.py register_a.csv register_b.csv sample_key.csv
```
