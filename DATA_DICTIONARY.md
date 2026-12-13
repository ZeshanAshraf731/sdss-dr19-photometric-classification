# Model D prediction catalogue: data dictionary

This document describes the Model D prediction catalogue and its
record-level audit.

## Files

- `collection60_unlabeled_predictions.csv`: compact prediction catalogue.
- `collection60_unlabeled_prediction_audit.csv`: predictions, class scores,
  source-row identifiers, coordinates, and quality flags.

Both files contain one row per record from the unlabelled input catalogue
and retain its original order.

## Identifying records

`source_row` is present in the audit file. It is the one-based position of
the data record in the original unlabelled CSV, excluding its header.

The supplied `objid` tokens are not unique. They must not be used as unique
row identifiers. `source_row` identifies a row in the specific input-file
version used for this analysis; it is not a recovered astronomical object
identifier.

The compact prediction file does not contain `source_row`. The audit file
already contains its prediction fields and can be used directly for
record-level analysis. If combining the two files, preserve their original
order until `source_row` has been attached to the prediction records.

## Fields in both files

| Field | Description |
|---|---|
| `objid` | Identifier token supplied in the input catalogue; not unique. |
| `predicted_class` | Predicted class: `GALAXY`, `QSO`, or `STAR`. |
| `predicted_label` | Encoded predicted class: 0 = GALAXY, 1 = QSO, 2 = STAR. |
| `confidence` | Maximum of the three Random Forest class scores. |

## Additional audit fields

| Field | Description |
|---|---|
| `source_row` | One-based data-row position in the original unlabelled input, excluding the header. |
| `ra` | Supplied right ascension, in degrees. |
| `dec` | Supplied declination, in degrees. |
| `type` | Supplied input type code; it is not a spectroscopic reference class. |
| `u_bin` | U-band bin defined below. |
| `probability_GALAXY` | Random Forest score for GALAXY. |
| `probability_QSO` | Random Forest score for QSO. |
| `probability_STAR` | Random Forest score for STAR. |
| `exact_probability_tie` | True if more than one class has exactly the maximum score. |
| `imputed_any` | True if at least one input band required imputation. |
| `imputed_feature_count` | Number of input bands requiring imputation. |
| `outside_training_range_any` | True if at least one observed band lies outside its training minimum–maximum range. |
| `outside_training_range_feature_count` | Number of observed bands outside their training ranges. |
| `imputed_u`, `imputed_g`, `imputed_r`, `imputed_i`, `imputed_z` | Band-specific imputation flags. |
| `outside_training_range_u`, `outside_training_range_g`, `outside_training_range_r`, `outside_training_range_i`, `outside_training_range_z` | Band-specific flags for observed values outside their training ranges. |

Non-finite input band values and the sentinel value `-9999` were marked
missing before imputation. Range flags are calculated for observed values.
They assess individual bands and do not establish joint feature-space support.

## U-band bins

| `u_bin` | Interval |
|---|---|
| 0 | `u <= 19.59996000` |
| 1 | `19.59996000 < u < 20.53282250` |
| 2 | `20.53282250 <= u <= 22.77541000` |
| 3 | `22.77541000 < u <= 26.13805020` |
| 4 | `u > 26.13805020` |

Stored SQL bin assignments in the labelled sample should be retained.
Exported decimal values near a boundary can be rounded relative to the
values used by the SQL query.

## Interpreting the scores

The class scores are returned by the Random Forest. They have not been
calibrated for the unlabelled deployment catalogue. `confidence` should
therefore not be interpreted as a verified probability that an individual
prediction is correct.

The predicted class counts do not establish the true class proportions or
the accuracy of the unlabelled catalogue.
