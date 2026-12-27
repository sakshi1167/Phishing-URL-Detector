# Phishing URL Detector

A Python cybersecurity portfolio project that analyzes URL structure and uses
a Random Forest classifier to identify URLs that may be phishing. It includes
a Streamlit dashboard, a command-line predictor, shared URL feature extraction,
and measured evaluation on a hostname-held-out test set.

> **Safety note:** The model's “legitimate” classification is not proof that a
> website is safe. The application examines URL text only; it never visits a
> submitted address, downloads webpage content, or executes remote code.

## Problem statement

Phishing links can disguise their destination using misleading hostnames,
unusual subdomains, suspicious terms, IP addresses, URL shorteners, and
obfuscated characters. This project demonstrates a supervised machine-learning
approach for identifying such URL-level signals and presenting a risk indicator
for further human review.

## Project goals

- Extract useful numeric characteristics from a URL without contacting it.
- Train a Random Forest using authentic, publicly available labeled data.
- Use one shared feature-extraction implementation in both training and
  prediction.
- Reduce host-based evaluation leakage by keeping each normalized hostname
  entirely in either the training or test split.
- Present predictions, extracted features, evaluation results, and
  session-only history in a Streamlit dashboard.

## Features

- URL input and validation with clear error feedback.
- Seventeen URL-only features, including URL length, punctuation, hostname
  structure, IP-address presence, suspicious terms, HTTPS, URL-shortener
  presence, query parameters, and percent encoding.
- Random Forest classification and an uncalibrated phishing score.
- Risk-level indicator and feature inspection.
- Accuracy, phishing precision, phishing recall, phishing F1-score, and a
  confusion matrix from the held-out test set.
- Prediction history held only in the current Streamlit session.
- No automated visits to submitted URLs.

## System architecture

```text
UCI dataset CSV
   │
   ├── train_model.py ──> feature_extraction.py ──> Random Forest
   │                                              ├── models/phishing_model.joblib
   │                                              ├── models/metrics.json
   │                                              └── evaluation charts
   │
   └── app.py / predict.py ──> feature_extraction.py ──> saved model
                                  │                         │
                                  └──── prediction result ──┘
                                            │
                              Streamlit dashboard / CLI
```

`feature_extraction.py` owns URL validation and feature extraction. Both
`train_model.py` and `predict.py` call that same function, keeping feature
names and order consistent.

## Project structure

```text
phishing/
├── dataset/
│   └── README.md                    # Dataset attribution and download guide
├── models/                          # Generated and Git-ignored model outputs
├── app.py                           # Streamlit dashboard
├── feature_extraction.py            # Shared URL validation and features
├── predict.py                       # Prediction API and command-line tool
├── train_model.py                   # Data loading, training, evaluation
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Excludes data, models, environments, secrets
└── README.md
```

## Dataset

This project uses the **PhiUSIIL Phishing URL Dataset** from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset).
UCI describes 235,795 records: 134,850 legitimate and 100,945 phishing URLs.
The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
credit Prasad and Chandra when redistributing or adapting it. See
[`dataset/README.md`](dataset/README.md) for the source and download steps.

The source CSV contains the raw `URL` and lowercase `label` columns, along with
additional URL and webpage-derived fields. Training deliberately uses only
`URL` and `label`; the dataset's precomputed features are not used. Label `0`
means phishing and label `1` means legitimate. Empty rows and exact duplicate
URLs are removed.

### Download the dataset

1. Download the ZIP file from the UCI dataset page linked above.
2. Extract `PhiUSIIL_Phishing_URL_Dataset.csv`.
3. Place the CSV at:

   ```text
   dataset/PhiUSIIL_Phishing_URL_Dataset.csv
   ```

The dataset, ZIP archive, and any nested extracted files are excluded from Git.
Users should download the dataset from UCI themselves and comply with its
license.

## Machine-learning approach

The model is a scikit-learn `RandomForestClassifier` with 150 trees,
`class_weight="balanced"`, and random seed 42. A Random Forest combines
predictions from multiple decision trees; balanced class weights increase the
training penalty for errors on the less frequent class.

The script removes exact duplicate URL strings and uses an 80/20
`GroupShuffleSplit` keyed by normalized hostname. No hostname appears in both
sets, which provides a more meaningful check of performance on unseen hosts
than a random URL-level split. The split is reproducible with seed 42 but is
not stratified; class counts for the measured split are shown below. Results
are dataset-specific and do not establish performance against new, live
phishing campaigns.

## Model evaluation

These are the **actual results** from the saved training run, independently
checked by reproducing its hostname-grouped test split and running the saved
model on it. There are 235,795 source rows; after removing 425 exact duplicate
URLs, 235,370 rows were used. The held-out test set contains 47,514 URLs.

| Metric | Result |
| --- | ---: |
| Accuracy | 99.58% |
| Phishing precision | 99.83% |
| Phishing recall | 99.20% |
| Phishing F1-score | 99.52% |
| Train/test hostname overlap | 0 |

Confusion matrix, with rows as true labels and columns as predictions
(phishing, legitimate):

| True \ Predicted | Phishing | Legitimate |
| --- | ---: | ---: |
| Phishing | 20,329 | 163 |
| Legitimate | 35 | 26,987 |

Metrics are saved to `models/metrics.json` after training. The model artifact,
metrics, and generated charts are intentionally ignored by Git; regenerate
them locally with the instructions below. Model confidence is not a guarantee
of website safety.

### Generalization limitation found during verification

The held-out UCI metrics do not guarantee good behavior on every kind of URL.
In a local spot-check, five short root URLs commonly used as benign examples
(`example.com`, `example.org`, `www.google.com`, `github.com`, and
`www.microsoft.com`) were all classified as potentially phishing with a 100% model
score. These predictions are false positives for the intended examples and
show that short, previously unseen URL shapes may be poorly represented by the
training data. The Random Forest score is not calibrated confidence. Do not
use this model alone to block sites or declare destinations safe. Improving
this limitation requires representative external benign/phishing examples,
domain-aware validation, and threshold/calibration work—not a hardcoded
allowlist.

## Installation

Requirements: Python 3.10 or newer and Windows PowerShell (commands below) or
an equivalent terminal.

From the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, use the Python executable
directly as `.\.venv\Scripts\python.exe`.

## Train and evaluate

After placing the UCI CSV in `dataset/`, run:

```powershell
python train_model.py
```

The script saves the trained model, measured metrics, confusion matrix, and
feature-importance chart under `models/`.

## Run the application

```powershell
streamlit run app.py
```

To make a terminal prediction without opening the dashboard:

```powershell
python predict.py "https://example.com/account/verify"
```

The example is for testing input handling and is not a ground-truth security
label. Do not open suspicious URLs to test this project.

## Screenshots

Add a screenshot after running the application, for example:

```markdown
![Phishing URL Detector dashboard]("C:\Users\Sakshi\OneDrive\Pictures\Screenshots\Screenshot 2026-12-27 211646.png")
```

## Security and privacy notes

- Predictions analyze URL text only; no network request is made to the
  destination.
- Do not treat a “legitimate” prediction as a safety guarantee.
- Do not commit API keys, credentials, private data, the downloaded dataset,
  or generated model artifacts.
- Joblib model files can execute code when loaded. Only load model files you
  created or otherwise trust.

## Future work

- Evaluate on a newer, independently collected dataset and time-based split.
- Calibrate probabilities and select thresholds using a validation set.
- Add automated unit tests and reproducible experiment tracking.
- Consider explainability for individual URL predictions.

## Citation

Prasad, A. & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website) Dataset*.
UCI Machine Learning Repository. [Dataset page](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset).
Licensed under CC BY 4.0.
