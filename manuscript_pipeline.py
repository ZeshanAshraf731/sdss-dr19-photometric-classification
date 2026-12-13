"""Standalone reproduction of the completed Model D workflow.

Only two data inputs are required beside the numbered scripts:
collection45_labeled_sample.csv and Unlabeled.csv. No imports or runtime
dependencies on the old project are used. Outputs are confined to the chosen
output directory. All numbered scripts support --data-dir and --output-dir.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from decimal import Decimal
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


BANDS = ['u', 'g', 'r', 'i', 'z']
COLORS = ['u-g', 'g-r', 'r-i', 'i-z']
CLASS_MAP = {'GALAXY': 0, 'QSO': 1, 'STAR': 2}
CLASSES = list(CLASS_MAP)
SEED = 128
EDGES = tuple(map(Decimal, ['19.59996000', '20.53282250', '22.77541000', '26.13805020']))
EXPECTED_HASHES = {
    'collection45_labeled_sample.csv': 'b22e7c5190267bc81fa4f93f8317a798fd39d1495bb18846c389b23cd243d8b1',
    'Unlabeled.csv': '1f23a4476838dbc1a8106680a97ae567702f4fea63697020e3809eda3f400cc1',
}
VERSIONS = {
    'numpy': '2.5.4', 'pandas': '3.0.6', 'scipy': '1.18.1',
    'scikit-learn': '1.9.1', 'joblib': '1.6.0', 'matplotlib': '3.11.2',
}
RF_PARAMS = dict(n_estimators=200, max_features='sqrt', min_samples_leaf=1,
                 class_weight=None, random_state=SEED, n_jobs=-1)
KNN_PARAMS = dict(n_neighbors=3, weights='uniform', metric='minkowski', p=2, n_jobs=-1)
CANDIDATES = {
    'knn_magnitudes': ('knn', False), 'knn_colors': ('knn', True),
    'rf_magnitudes': ('rf', False), 'rf_colors': ('rf', True),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def settings():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    data = args.data_dir.resolve()
    output = (args.output_dir or (data / 'outputs')).resolve()
    return data, output


def environment():
    return {'python': platform.python_version(), 'packages': {
        name: importlib.metadata.version(name) for name in VERSIONS
    }}


def require_environment():
    found = environment()
    mismatch = {name: {'expected': version, 'found': found['packages'][name]}
                for name, version in VERSIONS.items() if found['packages'][name] != version}
    require(not mismatch, 'Use the recorded reproduction environment first: ' + json.dumps(mismatch))
    return found


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_json(path):
    require(path.is_file(), 'Run the preceding step first; missing ' + str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def save_csv(path, table, string_columns=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    restored = pd.read_csv(path, dtype={name: 'string' for name in string_columns},
                           float_precision='round_trip', keep_default_na=False)
    # String dtype can differ from object dtype while its values are identical.
    for column in table:
        if column in string_columns:
            require(table[column].astype(str).tolist() == restored[column].astype(str).tolist(),
                    'CSV string round-trip failed: ' + column)
        elif pd.api.types.is_numeric_dtype(table[column]) or pd.api.types.is_bool_dtype(table[column]):
            require(np.array_equal(table[column].to_numpy(), restored[column].to_numpy(), equal_nan=True),
                    'CSV numeric round-trip failed: ' + column)
        else:
            require(table[column].astype(str).tolist() == restored[column].astype(str).tolist(),
                    'CSV round-trip failed: ' + column)


def verify_inputs(data):
    actual = {}
    for filename, expected in EXPECTED_HASHES.items():
        path = data / filename
        require(path.is_file(), 'Place the unchanged input file beside the scripts: ' + str(path))
        actual[filename] = sha256(path)
        require(actual[filename] == expected,
                'Input differs from the original selected file: ' + filename +
                '. Copy the original CSV without opening and resaving it.')
    return actual


def labeled(data):
    return pd.read_csv(data / 'collection45_labeled_sample.csv',
                       dtype={'objid': 'string', 'class': 'string'}, float_precision='round_trip')


def unlabeled(data):
    # Preserve the supplied decimal tokens before the same conversion used in Step 60.
    return pd.read_csv(data / 'Unlabeled.csv', dtype=str, keep_default_na=False, na_filter=False)


def clean_bands(table):
    numeric = table[BANDS].apply(pd.to_numeric, errors='coerce')
    values = numeric.to_numpy(dtype=float)
    invalid = (~np.isfinite(values)) | (values == -9999.0)
    return pd.DataFrame(np.where(invalid, np.nan, values), columns=BANDS), invalid


def add_colors(values):
    values = np.asarray(values, dtype=float)
    return np.column_stack([values, values[:, 0] - values[:, 1],
                            values[:, 1] - values[:, 2], values[:, 2] - values[:, 3],
                            values[:, 3] - values[:, 4]])


def u_bins(tokens):
    result = []
    for token in tokens.astype(str):
        value = Decimal(token.strip())
        require(value.is_finite(), 'A u value cannot be assigned to a bin: ' + token)
        result.append(0 if value <= EDGES[0] else 1 if value < EDGES[1] else
                      2 if value <= EDGES[2] else 3 if value <= EDGES[3] else 4)
    return np.asarray(result, dtype=int)


def metrics(actual, predicted):
    return {'records': int(len(actual)), 'accuracy': float(accuracy_score(actual, predicted)),
            'balanced_accuracy': float(balanced_accuracy_score(actual, predicted)),
            'macro_f1': float(f1_score(actual, predicted, labels=[0, 1, 2], average='macro', zero_division=0)),
            'weighted_f1': float(f1_score(actual, predicted, labels=[0, 1, 2], average='weighted', zero_division=0))}


def pipeline(kind, colors):
    steps = [('imputer', SimpleImputer(strategy='median'))]
    if colors:
        differences = Pipeline([
            ('differences', FunctionTransformer(np.diff, kw_args={'axis': 1}, validate=False)),
            ('negative', FunctionTransformer(np.negative, validate=False)),
        ])
        steps.append(('features', FeatureUnion([
            ('magnitudes', FunctionTransformer(validate=False)), ('colors', differences)])))
    if kind == 'knn':
        steps.append(('scaler', StandardScaler()))
        estimator = KNeighborsClassifier(**KNN_PARAMS)
    else:
        estimator = RandomForestClassifier(**RF_PARAMS)
    steps.append(('classifier', estimator))
    return Pipeline(steps)


def plot_backend():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def step01():
    print('STEP 01 - Verify manuscript input files')
    data, output = settings()
    hashes = verify_inputs(data)
    sample, raw = labeled(data), unlabeled(data)
    required = {'sample_row', 'candidate_row', 'objid', 'proximity_group', 'class', 'u_bin', *BANDS}
    require(required.issubset(sample), 'Labeled sample is missing required columns.')
    require(len(sample) == 90000 and len(raw) == 100000, 'Unexpected input record counts.')
    require(np.array_equal(sample.sample_row, np.arange(1, 90001)), 'Labeled row order changed.')
    for column in ['objid', 'candidate_row', 'proximity_group']:
        require(sample[column].is_unique, 'Repeated labeled tracking key: ' + column)
    require(sample.objid.str.fullmatch(r'[1-9][0-9]{0,18}').all(), 'Labeled IDs are not exact decimal strings.')
    require(sample['class'].value_counts().to_dict() == {'GALAXY': 30000, 'QSO': 30000, 'STAR': 30000},
            'Unexpected class counts.')
    require(sample.u_bin.isin(range(5)).all(), 'Invalid stored SQL u-bin.')
    X, missing = clean_bands(sample)
    require(not missing.any(), 'The selected labeled sample has invalid raw bands.')
    rawX, rawmissing = clean_bands(raw)
    require({'objid', 'ra', 'dec', 'type', *BANDS}.issubset(raw), 'Unlabeled columns missing.')
    bin_mismatch = sample.u_bin.to_numpy() != u_bins(sample.u)
    directory = output / '01_input_audit'
    directory.mkdir(parents=True, exist_ok=True)
    save_csv(directory / 'class_bin_counts.csv', sample.groupby(['class', 'u_bin']).size().rename('records').reset_index())
    save_csv(directory / 'stored_bin_boundary_audit.csv',
             sample.loc[bin_mismatch, ['sample_row', 'candidate_row', 'objid', 'u', 'u_bin']], ['objid'])
    summary = {
        'input_sha256': hashes, 'environment': environment(), 'labeled_records': len(sample),
        'unlabeled_records': len(raw), 'class_mapping': CLASS_MAP, 'raw_feature_order': BANDS,
        'labeled_invalid_cells': int(missing.sum()),
        'unlabeled_invalid_cells': int(rawmissing.sum()),
        'unlabeled_imputed_records_expected': int(rawmissing.any(axis=1).sum()),
        'unlabeled_unique_objid_tokens': int(raw.objid.nunique()),
        'stored_bin_vs_exported_value_differences': int(bin_mismatch.sum()),
        'bin_policy': 'Preserve validated stored SQL bins; do not recompute them from rounded CSV values.',
        'external_reference_validation_reproduced': False,
    }
    save_json(directory / 'input_manifest.json', summary)
    require(verify_inputs(data) == hashes, 'Input changed during audit.')
    print(json.dumps(summary, indent=2))
    print('STEP 01 COMPLETE. Inputs preserved. No split or model fit yet.')


def step02():
    print('STEP 02 - Reproduce the labeled training/test split')
    data, output = settings()
    verify_inputs(data)
    read_json(output / '01_input_audit' / 'input_manifest.json')
    sample = labeled(data)
    X = sample[BANDS].apply(pd.to_numeric, errors='raise').astype('float64')
    y = sample['class'].map(CLASS_MAP).astype('int64').rename('encoded_label')
    strata = sample['class'].astype(str) + '|u' + sample.u_bin.astype(str)
    positions = np.arange(len(sample), dtype=np.int64)
    train, test = train_test_split(positions, test_size=0.30, random_state=SEED,
                                   shuffle=True, stratify=strata)
    require(len(train) == 63000 and len(test) == 27000, 'Wrong partition sizes.')
    require(not np.intersect1d(train, test).size, 'Partition overlap.')
    require(np.array_equal(np.sort(np.concatenate([train, test])), positions), 'Incomplete split.')
    for column in ['objid', 'proximity_group']:
        require(not set(sample.iloc[train][column]) & set(sample.iloc[test][column]), 'Tracking overlap: ' + column)
    directory = output / '02_split'
    directory.mkdir(parents=True, exist_ok=True)
    # Preserve the original tracking contract; coordinates remain in the input CSV.
    tracking_columns = ['sample_row', 'candidate_row', 'objid', 'proximity_group', 'class', 'u_bin']
    for name, chosen in [('train', train), ('test', test)]:
        payload = {'partition': name, 'X': X.iloc[chosen].reset_index(drop=True),
                   'y': y.iloc[chosen].reset_index(drop=True),
                   'strata': strata.iloc[chosen].reset_index(drop=True),
                   'row_tracking': sample.iloc[chosen][tracking_columns].reset_index(drop=True),
                   'sample_positions': chosen, 'feature_order': BANDS,
                   'class_mapping': CLASS_MAP, 'scaled': False, 'imputed': False}
        joblib.dump(payload, directory / f'{name}_raw.joblib', compress=3)
        restored = joblib.load(directory / f'{name}_raw.joblib')
        pd.testing.assert_frame_equal(payload['X'], restored['X'], check_exact=True)
    assignment = sample[tracking_columns].copy()
    assignment.insert(0, 'sample_position', positions)
    assignment['encoded_label'], assignment['stratum'] = y.to_numpy(), strata.to_numpy()
    assignment['split'] = 'train'
    assignment.loc[test, 'split'] = 'test'
    save_csv(directory / 'split_assignment.csv', assignment, ['objid', 'class', 'stratum', 'split'])
    counts = pd.crosstab([assignment['class'], assignment.u_bin], assignment['split']).reset_index()
    save_csv(directory / 'class_bin_balance.csv', counts)
    save_json(directory / 'split_manifest.json', {'train_records': len(train), 'test_records': len(test),
              'random_state': SEED, 'stratification': ['class', 'stored SQL u_bin'],
              'train_sha256': sha256(directory / 'train_raw.joblib'),
              'test_sha256': sha256(directory / 'test_raw.joblib')})
    print(counts.to_string(index=False))
    print('STEP 02 COMPLETE. 63,000 training / 27,000 test. No preprocessing fitted.')


def load_partition(output, name):
    manifest = read_json(output / '02_split' / 'split_manifest.json')
    path = output / '02_split' / f'{name}_raw.joblib'
    require(sha256(path) == manifest[f'{name}_sha256'], 'Saved partition changed.')
    payload = joblib.load(path)
    require(payload['partition'] == name and payload['feature_order'] == BANDS, 'Partition contract changed.')
    return payload


def step03():
    print('STEP 03 - Compare the four candidates using training-only CV')
    data, output = settings()
    verify_inputs(data)
    env = require_environment()
    train = load_partition(output, 'train')
    X, invalid = clean_bands(train['X'])
    y = train['y'].to_numpy(dtype=int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    records, folds = [], np.zeros(len(X), dtype=int)
    for fold, (fit, validation) in enumerate(cv.split(X, train['strata']), start=1):
        folds[validation] = fold
        for candidate_id, (kind, colors) in CANDIDATES.items():
            model = pipeline(kind, colors)
            started = time.perf_counter()
            model.fit(X.iloc[fit], y[fit])
            require(np.allclose(model.named_steps['imputer'].statistics_, X.iloc[fit].median(),
                                rtol=0, atol=1e-12), 'Fold imputer leakage check failed.')
            predicted = model.predict(X.iloc[validation])
            score = metrics(y[validation], predicted)
            records.append({'candidate_id': candidate_id, 'fold': fold, **score})
            print(f'Fold {fold}/5 {candidate_id}: macro-F1={score["macro_f1"]:.6f}; '
                  f'elapsed={time.perf_counter() - started:.2f}s', flush=True)
    table = pd.DataFrame(records)
    summary = table.groupby('candidate_id').agg(
        folds=('fold', 'nunique'), accuracy_mean=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'),
        macro_f1_mean=('macro_f1', 'mean'), macro_f1_std=('macro_f1', 'std'),
        weighted_f1_mean=('weighted_f1', 'mean'), weighted_f1_std=('weighted_f1', 'std')).reset_index()
    summary = summary.sort_values(['macro_f1_mean', 'accuracy_mean', 'weighted_f1_mean', 'candidate_id'],
                                  ascending=[False, False, False, True]).reset_index(drop=True)
    directory = output / '03_cv'
    directory.mkdir(parents=True, exist_ok=True)
    save_csv(directory / 'fold_metrics.csv', table, ['candidate_id'])
    save_csv(directory / 'model_comparison.csv', summary, ['candidate_id'])
    assignments = train['row_tracking'].copy()
    assignments.insert(0, 'training_position', np.arange(len(X)))
    assignments['sample_position'] = train['sample_positions']
    assignments['encoded_label'], assignments['validation_fold'] = y, folds
    save_csv(directory / 'fold_assignment.csv', assignments, ['objid', 'class'])
    winner = str(summary.iloc[0].candidate_id)
    save_json(directory / 'selected_candidate.json', {'candidate_id': winner,
              'cv_macro_f1': float(summary.iloc[0].macro_f1_mean), 'environment': env,
              'training_sha256': sha256(output / '02_split' / 'train_raw.joblib'),
              'test_loaded': False})
    plt = plot_backend()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(summary.candidate_id, summary.macro_f1_mean, yerr=summary.macro_f1_std, capsize=3)
    ax.set(ylim=(0, 1), ylabel='Mean macro-F1', title='Training-only five-fold CV; bars show fold SD')
    fig.tight_layout(); fig.savefig(directory / 'cv_comparison.png', dpi=180); plt.close(fig)
    print(summary.to_string(index=False))
    print(f'STEP 03 COMPLETE. Selected {winner}. The held-out test was not loaded.')


def step04():
    print('STEP 04 - Fit and evaluate the CV-selected Model D')
    data, output = settings()
    verify_inputs(data)
    env = require_environment()
    selection = read_json(output / '03_cv' / 'selected_candidate.json')
    require(selection['candidate_id'] == 'rf_colors',
            'The rebuilt CV did not select rf_colors. Inspect the discrepancy before continuing.')
    train = load_partition(output, 'train')
    require(selection['training_sha256'] == sha256(output / '02_split' / 'train_raw.joblib'),
            'CV training source changed.')
    # The held-out partition is loaded only after validating the saved selection.
    test = load_partition(output, 'test')
    Xtrain, badtrain = clean_bands(train['X'])
    Xtest, badtest = clean_bands(test['X'])
    imputer = SimpleImputer(strategy='median')
    classifier = RandomForestClassifier(**RF_PARAMS)
    classifier.fit(add_colors(imputer.fit_transform(Xtrain)), train['y'].to_numpy(dtype=int))
    transformed = add_colors(imputer.transform(Xtest))
    predicted = classifier.predict(transformed)
    probabilities = classifier.predict_proba(transformed)
    y = test['y'].to_numpy(dtype=int)
    score = metrics(y, predicted)
    matrix = confusion_matrix(y, predicted, labels=[0, 1, 2])
    report = classification_report(y, predicted, labels=[0, 1, 2], target_names=CLASSES,
                                    digits=4, zero_division=0)
    directory = output / '04_model_d'
    directory.mkdir(parents=True, exist_ok=True)
    bundle = {'model_name': 'Random Forest: magnitudes + colors', 'imputer': imputer,
              'classifier': classifier, 'raw_feature_order': BANDS, 'color_feature_order': COLORS,
              'class_mapping': CLASS_MAP, 'training_records': len(Xtrain),
              'training_minimum': Xtrain.min().to_numpy(), 'training_maximum': Xtrain.max().to_numpy(),
              'training_sha256': sha256(output / '02_split' / 'train_raw.joblib'),
              'unlabeled_input_sha256': EXPECTED_HASHES['Unlabeled.csv'], 'environment': env}
    joblib.dump(bundle, directory / 'model_D_bundle.joblib', compress=3)
    restored = joblib.load(directory / 'model_D_bundle.joblib')
    require(np.array_equal(restored['imputer'].statistics_, imputer.statistics_), 'Model reload failed.')
    (directory / 'classification_report.txt').write_text(report, encoding='utf-8')
    save_csv(directory / 'test_metrics.csv', pd.DataFrame([score]))
    save_csv(directory / 'confusion_matrix.csv',
             pd.DataFrame(matrix, columns=CLASSES).assign(actual_class=CLASSES))
    rows = test['row_tracking'].copy()
    rows['predicted_label'] = predicted
    for index, name in enumerate(CLASSES):
        rows[f'probability_{name}'] = probabilities[:, index]
    save_csv(directory / 'test_predictions.csv', rows, ['objid', 'class'])
    bins = []
    for number in range(5):
        mask = test['row_tracking'].u_bin.to_numpy() == number
        bins.append({'u_bin': number, **metrics(y[mask], predicted[mask])})
    save_csv(directory / 'u_bin_metrics.csv', pd.DataFrame(bins))
    save_json(directory / 'model_manifest.json', {'metrics': score, 'random_forest_parameters': RF_PARAMS,
              'training_records': len(Xtrain), 'test_records': len(Xtest), 'environment': env,
              'model_sha256': sha256(directory / 'model_D_bundle.joblib'),
              'confusion_matrix': matrix.tolist(), 'refitted_on_all_90000': False})
    plt = plot_backend()
    fig, ax = plt.subplots(figsize=(5, 4.5)); ax.imshow(matrix, cmap='Blues')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                    color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel='Predicted', ylabel='Reference', title='Model D: held-out broader sample')
    fig.tight_layout(); fig.savefig(directory / 'heldout_confusion_matrix.png', dpi=180); plt.close(fig)
    print(report); print(json.dumps(score, indent=2))
    print('STEP 04 COMPLETE. Model fit used 63,000 training records.')


def step05():
    print('STEP 05 - Predict all unlabeled records with the saved Model D')
    data, output = settings()
    verify_inputs(data)
    require_environment()
    manifest = read_json(output / '04_model_d' / 'model_manifest.json')
    model_path = output / '04_model_d' / 'model_D_bundle.joblib'
    model_before = sha256(model_path)
    require(model_before == manifest['model_sha256'], 'Saved model changed.')
    bundle = joblib.load(model_path)
    raw = unlabeled(data)
    X, invalid = clean_bands(raw)
    imputer, classifier = bundle['imputer'], bundle['classifier']
    statistics = imputer.statistics_.copy()
    modelX = add_colors(imputer.transform(X))
    probabilities = classifier.predict_proba(modelX)
    predicted = classifier.predict(modelX).astype(int)
    require(np.array_equal(classifier.classes_, [0, 1, 2]), 'Class order changed.')
    require(np.array_equal(np.argmax(probabilities, axis=1), predicted), 'Class/score mismatch.')
    confidence = probabilities.max(axis=1)
    tie = (probabilities == confidence[:, None]).sum(axis=1) > 1
    observed = ~invalid
    outside = observed & ((X.to_numpy() < bundle['training_minimum']) |
                          (X.to_numpy() > bundle['training_maximum']))
    class_names = np.asarray([CLASSES[value] for value in predicted], dtype=object)
    exported = pd.DataFrame({'objid': raw.objid.astype(str), 'predicted_class': class_names,
                             'predicted_label': predicted, 'confidence': confidence})
    audit = pd.DataFrame({'source_row': np.arange(1, len(raw) + 1), 'objid': raw.objid.astype(str),
                          'ra': pd.to_numeric(raw.ra, errors='coerce'), 'dec': pd.to_numeric(raw.dec, errors='coerce'),
                          'type': raw.type.astype(str), 'u_bin': u_bins(raw.u),
                          'predicted_class': class_names, 'predicted_label': predicted,
                          'probability_GALAXY': probabilities[:, 0], 'probability_QSO': probabilities[:, 1],
                          'probability_STAR': probabilities[:, 2], 'confidence': confidence,
                          'exact_probability_tie': tie, 'imputed_any': invalid.any(axis=1),
                          'imputed_feature_count': invalid.sum(axis=1),
                          'outside_training_range_any': outside.any(axis=1),
                          'outside_training_range_feature_count': outside.sum(axis=1)})
    for index, band in enumerate(BANDS):
        audit[f'imputed_{band}'] = invalid[:, index]
        audit[f'outside_training_range_{band}'] = outside[:, index]
    directory = output / '05_predictions'
    directory.mkdir(parents=True, exist_ok=True)
    save_csv(directory / 'collection60_unlabeled_predictions.csv', exported, ['objid', 'predicted_class'])
    save_csv(directory / 'collection60_unlabeled_prediction_audit.csv', audit, ['objid', 'type', 'predicted_class'])
    quality = pd.DataFrame([{'feature': band,
                            'training_minimum': float(bundle['training_minimum'][index]),
                            'training_maximum': float(bundle['training_maximum'][index]),
                            'invalid_values_marked_missing': int(invalid[:, index].sum()),
                            'observed_values': int(observed[:, index].sum()),
                            'outside_training_range_observed_values': int(outside[:, index].sum())}
                           for index, band in enumerate(BANDS)])
    save_csv(directory / 'per_band_quality.csv', quality, ['feature'])
    require(np.array_equal(statistics, imputer.statistics_), 'Prediction changed imputer statistics.')
    require(sha256(model_path) == model_before, 'Prediction changed the saved model.')
    summary = {'records': len(raw), 'class_counts': {name: int((class_names == name).sum()) for name in CLASSES},
               'imputed_records': int(invalid.any(axis=1).sum()), 'imputed_cells': int(invalid.sum()),
               'outside_training_range_records': int(outside.any(axis=1).sum()),
               'exact_probability_ties': int(tie.sum()), 'confidence_at_least_0_90': int((confidence >= 0.9).sum()),
               'model_refitted': False, 'unlabeled_accuracy_known': False,
               'confidence_definition': 'Raw maximum Random Forest class probability; uncalibrated.',
               'input_sha256': verify_inputs(data),
               'predictions_sha256': sha256(directory / 'collection60_unlabeled_predictions.csv'),
               'audit_sha256': sha256(directory / 'collection60_unlabeled_prediction_audit.csv')}
    save_json(directory / 'prediction_manifest.json', summary)
    print(json.dumps(summary, indent=2))
    print('STEP 05 COMPLETE. All records preserved in original order.')


def step06():
    print('STEP 06 - Audit saved predictions and quality flags')
    data, output = settings()
    verify_inputs(data)
    source = output / '05_predictions'
    manifest = read_json(source / 'prediction_manifest.json')
    prediction_path = source / 'collection60_unlabeled_predictions.csv'
    audit_path = source / 'collection60_unlabeled_prediction_audit.csv'
    require(sha256(prediction_path) == manifest['predictions_sha256'] and
            sha256(audit_path) == manifest['audit_sha256'], 'Prediction artifacts changed.')
    raw = unlabeled(data)
    exported = pd.read_csv(prediction_path, dtype={'objid': str}, float_precision='round_trip')
    audit = pd.read_csv(audit_path, dtype={'objid': str, 'type': str}, float_precision='round_trip')
    require(len(raw) == len(exported) == len(audit) == 100000, 'Row count mismatch.')
    require(np.array_equal(audit.source_row, np.arange(1, len(raw) + 1)), 'Source row order mismatch.')
    require(raw.objid.tolist() == audit.objid.tolist(), 'Identifier token order mismatch.')
    for field in ['objid', 'predicted_class', 'predicted_label', 'confidence']:
        require(exported[field].tolist() == audit[field].tolist(), 'Prediction/audit mismatch: ' + field)
    probabilities = audit[[f'probability_{name}' for name in CLASSES]].to_numpy()
    require(np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12), 'Probability sum mismatch.')
    require(np.array_equal(probabilities.max(axis=1), audit.confidence), 'Confidence mismatch.')
    require(np.array_equal(audit.predicted_class.map(CLASS_MAP), audit.predicted_label), 'Class mapping mismatch.')
    directory = output / '06_final_audit'; directory.mkdir(parents=True, exist_ok=True)
    counts = audit.predicted_class.value_counts().reindex(CLASSES, fill_value=0).rename_axis('predicted_class').rename('records').reset_index()
    counts['percent'] = counts.records / len(raw) * 100
    save_csv(directory / 'class_distribution.csv', counts, ['predicted_class'])
    tiers = pd.cut(audit.confidence, [0, .5, .7, .9, 1.000001], right=False,
                   labels=['<0.50', '0.50-<0.70', '0.70-<0.90', '>=0.90'])
    tier_counts = tiers.value_counts(sort=False).rename_axis('confidence_tier').rename('records').reset_index()
    save_csv(directory / 'confidence_tiers.csv', tier_counts, ['confidence_tier'])
    type_counts = pd.crosstab(audit.type, audit.predicted_class).reindex(columns=CLASSES, fill_value=0)
    save_csv(directory / 'type_prediction_counts.csv', type_counts.reset_index(), ['type'])
    by_u = audit.groupby('u_bin').agg(records=('source_row', 'size'), mean_confidence=('confidence', 'mean'),
                                    imputed_records=('imputed_any', 'sum'),
                                    outside_training_range_records=('outside_training_range_any', 'sum')).reset_index()
    u_classes = pd.crosstab(audit.u_bin, audit.predicted_class).reindex(columns=CLASSES, fill_value=0).reset_index()
    by_u = by_u.merge(u_classes, on='u_bin', validate='one_to_one')
    save_csv(directory / 'u_bin_summary.csv', by_u)
    summary = {**manifest, 'unique_source_rows': int(audit.source_row.nunique()),
               'unique_supplied_objid_tokens': int(raw.objid.nunique()),
               'record_order_verified': True, 'classifier_rerun_in_audit': False,
               'external_reference_validation_reproduced': False,
               'reference_context': 'Separate independent validation datasets are not supplied by these two CSVs.'}
    save_json(directory / 'final_summary.json', summary)
    plt = plot_backend(); fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(counts.predicted_class, counts.records, color=['tab:blue', 'tab:orange', 'tab:green'])
    axes[0].set(title='Model D prediction counts', ylabel='Records')
    axes[1].bar(tier_counts.confidence_tier.astype(str), tier_counts.records)
    axes[1].set(title='Uncalibrated maximum class scores', ylabel='Records')
    fig.tight_layout(); fig.savefig(directory / 'prediction_audit.png', dpi=180); plt.close(fig)
    print(counts.to_string(index=False)); print(tier_counts.to_string(index=False))
    print(json.dumps(summary, indent=2))
    print('STEP 06 COMPLETE. The two-file Model D reproduction is finished.')
