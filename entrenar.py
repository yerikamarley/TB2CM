import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
FEATURES = ('animo_0a10', 'interes_0a10', 'energia_0a10', 'sueno_horas',
            'sangrado_activo', 'dias_desde_inicio')


def read_rows(directory, name):
    with (directory / name).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def metrics(labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return dict(zip(('tn', 'fp', 'fn', 'tp'), map(int, (tn, fp, fn, tp))))


def features(row):
    return [float(row[key]) if key != 'sangrado_activo'
            else float(row['sangrado'] in ('inicio', 'continua')) for key in FEATURES]


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'datos'
    profiles = read_rows(data, 'perfiles.csv')
    profile_by_id = {p['id']: p for p in profiles}
    days = defaultdict(dict)
    samples = defaultdict(list)
    for row in read_rows(data, 'registros_diarios.csv'):
        index = int(row['dia'])
        days[row['id']][index] = features(row)

   
    for row in read_rows(data, 'etiquetas_pronostico.csv'):
        pid, cutoff = row['id'], int(row['dia_corte'])
        past = [days[pid][day] for day in range(cutoff - 6, cutoff + 1)]
        label = int(row['animo_bajo_3_dias_siguientes'])
        samples[profile_by_id[pid]['conjunto']].append(
            (np.ravel(past), label, int(past[-1][0] < 5), pid, cutoff))

    def split(name):
        x, y, prior, _, _ = zip(*samples[name])
        return np.array(x), np.array(y), np.array(prior)

    x_train, y_train, _ = split('entrenamiento')
    x_val, y_val, _ = split('validacion')
    x_test, y_test, last_day = split('prueba')
    scaler = StandardScaler().fit(x_train)
    model = MLPClassifier(hidden_layer_sizes=(12, 6), max_iter=2000, random_state=42)
    model.fit(scaler.transform(x_train), y_train)
    candidate_thresholds = np.arange(.15, .86, .05)
    val_scores = model.predict_proba(scaler.transform(x_val))[:, 1]
    threshold = round(float(max(candidate_thresholds,
                                key=lambda t: (f1_score(y_val, val_scores >= t), -abs(t-.5)))), 2)
    test_scores = model.predict_proba(scaler.transform(x_test))[:, 1]
    test_flags = test_scores >= threshold
    first_signal = {}
    held_out = samples['prueba']
    for i, (_, label, current_low, pid, cutoff) in enumerate(held_out):
        if label:
            if not current_low and test_flags[i]:
                first_signal.setdefault(pid, cutoff)
    early_eligible = {pid for _, label, current_low, pid, _ in held_out if label and not current_low}
    summary = {
        'ventanas_prueba': len(y_test),
        'red': metrics(y_test, test_flags),
        'persistencia': metrics(y_test, last_day),
        'precision_promedio': round(float(average_precision_score(y_test, test_scores)), 4),
        'perfiles_anticipados': len(first_signal),
        'perfiles_elegibles': len(early_eligible),
    }
    model_json = {
        'features': FEATURES, 'threshold': threshold,
        'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
        'weights': [w.tolist() for w in model.coefs_],
        'bias': [w.tolist() for w in model.intercepts_],
    }

    (ROOT / 'modelo.json').write_text(json.dumps(model_json, indent=2), encoding='utf-8')
    (ROOT / 'resultados.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('Umbral seleccionado en validación:', threshold)


if __name__ == '__main__':
    main()
