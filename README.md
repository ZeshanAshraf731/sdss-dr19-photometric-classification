# SDSS DR19 photometric classification

This repository contains a reproduction workflow for a Random Forest
classifier, referred to as **Model D**, that predicts whether an SDSS
photometric source is a galaxy, quasar, or star.

The workflow starts from an existing 90,000-object labelled sample and a
100,000-object unlabelled catalogue. It covers input checks, a training/test
split, cross-validation, model fitting, prediction, and a record-level audit.

## Authors

- Umer Hameed Khan
- Muhammad Zeshan Ashraf — corresponding author
- Aneesa Fatima
- Yogesh Chandra

## Input files

Place the following files in the same directory as the Python scripts:

- `collection45_labeled_sample.csv` — the selected 90,000-object labelled
  sample.
- `Unlabeled.csv` — the 100,000-object catalogue used for prediction.

**Data availability:** The input files and the final prediction catalogue
are not yet included in this repository. Their archive link and DOI will be
added when the release is published.

The scripts check the SHA-256 hashes of the input files. Use the original
files without opening and resaving them, since resaving can change their
contents or formatting.

## Software environment

The original reproduction environment used Python 3.14.6 and the package
versions listed in `requirements-reproduction.txt`.

Create and activate a Python environment, then install the requirements:

```bash
python -m pip install -r requirements-reproduction.txt
```

The workflow uses the feature order `u`, `g`, `r`, `i`, `z`. The four colours
`u-g`, `g-r`, `r-i`, and `i-z` are constructed within the workflow.

## Running the workflow

Run the scripts in this order:

```bash
python step01_check_inputs.py
python step02_split_labeled_sample.py
python step03_compare_models_cv.py
python step04_fit_evaluate_model_d.py
python step05_predict_unlabeled.py
python step06_audit_predictions.py
```

| Step | Purpose | Output directory |
|---|---|---|
| 01 | Check input files, hashes, and schema | `outputs/01_input_audit` |
| 02 | Create the training/test split | `outputs/02_split` |
| 03 | Compare four candidate models using training-only cross-validation | `outputs/03_cv` |
| 04 | Fit and evaluate Model D | `outputs/04_model_d` |
| 05 | Predict the unlabelled catalogue | `outputs/05_predictions` |
| 06 | Audit the predictions and quality flags | `outputs/06_final_audit` |

By default, the scripts read the inputs from the script directory and write
results under `outputs`. Each script also accepts `--data-dir` and
`--output-dir` arguments.

## Main prediction products

After running Step 05, the principal outputs are:

- `outputs/05_predictions/collection60_unlabeled_predictions.csv`
- `outputs/05_predictions/collection60_unlabeled_prediction_audit.csv`

The compact prediction file contains the supplied `objid` token, predicted
class, encoded class label, and maximum Random Forest score.

The audit file also contains the predictions, individual class scores,
coordinates, and quality flags. Its `source_row` identifies the original
input data row using a one-based index, excluding the CSV header.

The supplied `objid` tokens are not unique. Use `source_row` to identify
records within this specific version of the input catalogue. It is not a
recovered astronomical object identifier.

## Interpretation

The three encoded classes are:

- `0`: GALAXY
- `1`: QSO
- `2`: STAR

The reported confidence is the maximum Random Forest class score. It has
not been calibrated as a probability of correctness for the unlabelled
catalogue. The catalogue's actual classification accuracy and true class
proportions are unknown.

Individual-band range flags identify observed values outside the
corresponding training ranges. They do not establish support in the
joint feature space or identify confirmed classification errors.

## Scope and limitations

This repository starts from the previously selected labelled CSV. It does
not recreate the upstream SDSS extraction, catalogue selection, or label
provenance from scratch.

The independent 1,500-object target-domain reference sample, the
300-object faint diagnostic probe, the 20,361 reserve candidates, and
their evaluations require additional datasets and scripts from the
original project. They cannot be reproduced from the two input files
listed above alone.

The training and test partitions are stratified by class and stored SQL
u-bin, using random state 128. Stored bin assignments should be retained:
an exported magnitude close to a boundary may be rounded relative to the
value used by the original SQL query.

## Reference results

The reported original workflow produced the following checkpoints:

- Held-out accuracy: **0.8758**
- Held-out macro-F1: **0.8758**
- Predicted classes: **36,625 GALAXY**, **6,334 QSO**, and **57,041 STAR**
- Records requiring imputation: **11**
- Records with at least one observed band outside its training range: **226**

These are reference results for comparison. Timings and serialized model
files may differ between environments.

## Data and code release

The permanent catalogue archive, DOI, and release version will be added
here when available. Licence information will be added after the authors
review the rights associated with the code and data.
