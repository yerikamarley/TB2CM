
import json
from urllib.parse import parse_qs
from wsgiref.simple_server import make_server

import numpy as np

from entrenar import ROOT, features, read_rows


DATA = ROOT / 'datos'
PROFILES = read_rows(DATA, 'perfiles.csv')
DAILY = {profile['id']: {} for profile in PROFILES}

for row in read_rows(DATA, 'registros_diarios.csv'):
    DAILY[row['id']][int(row['dia'])] = features(row)

ACTIVATION_PATTERN = [
    (6, 5, 4),
    (8, 7, 6),
    (9, 8, 7),
    (9, 9, 8),
    (8, 8, 7),
    (6, 6, 5),
]

ACTIVATION = {}

for row in read_rows(DATA, 'activacion_simulada.csv'):
    profile_id = row['id']
    start = int(row['inicio'])
    end = int(row['fin'])
    days = range(start, end + 1)

    if profile_id not in DAILY:
        raise ValueError(
            f'Perfil desconocido en activacion_simulada.csv: {profile_id}'
        )

    if len(days) != len(ACTIVATION_PATTERN) or not 1 <= start <= end <= 30:
        raise ValueError(
            f'El tramo de {profile_id} debe tener seis días consecutivos entre 1 y 30.'
        )

    ACTIVATION[profile_id] = dict(zip(days, ACTIVATION_PATTERN))


try:
    model = json.loads(
        (ROOT / 'modelo.json').read_text(encoding='utf-8')
    )

    metrics = json.loads(
        (ROOT / 'resultados.json').read_text(encoding='utf-8')
    )

    association_results = json.loads(
        (ROOT / 'resultados_asociaciones.json').read_text(
            encoding='utf-8'
        )
    )

except FileNotFoundError as error:
    raise RuntimeError(
        'Faltan archivos del modelo. Ejecuta primero '
        'python entrenar.py y python asociaciones.py'
    ) from error


MEAN = np.asarray(model['mean'])
SCALE = np.asarray(model['scale'])

LAYERS = tuple(
    (np.asarray(weights), np.asarray(bias))
    for weights, bias in zip(
        model['weights'],
        model['bias']
    )
)

THRESHOLD = model['threshold']


payload = json.dumps(
    {
        'profiles': PROFILES,
        'daily': DAILY,
        'activation': ACTIVATION,
        'metrics': metrics,
        'associations': association_results,
    },
    ensure_ascii=False,
    separators=(',', ':'),
).replace('<', '\\u003c')


PAGE = (
    (ROOT / 'plantilla.html')
    .read_text(encoding='utf-8')
    .replace('__SIMULATION_DATA__', payload)
)


def forecast(rows, day):
    history = [
        rows[d]
        for d in range(day - 6, day + 1)
    ]

    values = (
        np.ravel(history) - MEAN
    ) / SCALE

    for weights, bias in LAYERS[:-1]:
        values = np.maximum(
            0,
            values @ weights + bias
        )

    weights, bias = LAYERS[-1]

    logit = np.clip(
        (values @ weights + bias).item(),
        -700,
        700
    )

    return float(
        1 / (1 + np.exp(-logit))
    )


def respond(
    start_response,
    status,
    content,
    media_type='application/json'
):
    if media_type == 'application/json':
        content = json.dumps(
            content,
            ensure_ascii=False
        )

    body = content.encode('utf-8')

    start_response(
        status,
        [
            (
                'Content-Type',
                media_type + '; charset=utf-8'
            ),
            (
                'Content-Length',
                str(len(body))
            ),
        ],
    )

    return [body]


def app(environ, start_response):
    path = environ.get(
        'PATH_INFO',
        '/'
    )

    if environ.get('REQUEST_METHOD') != 'GET':
        start_response(
            '405 Method Not Allowed',
            [
                ('Allow', 'GET'),
                ('Content-Length', '0')
            ],
        )
        return [b'']

    if path == '/':
        return respond(
            start_response,
            '200 OK',
            PAGE,
            'text/html'
        )

    if path != '/api/pronostico':
        return respond(
            start_response,
            '404 Not Found',
            {
                'error': 'Ruta desconocida'
            }
        )

    query = parse_qs(
        environ.get('QUERY_STRING', '')
    )

    profile = query.get(
        'perfil',
        ['']
    )[0]

    try:
        day = int(
            query.get('dia', [''])[0]
        )
    except ValueError:
        day = 0

    if profile not in DAILY or not 7 <= day <= 27:
        return respond(
            start_response,
            '400 Bad Request',
            {
                'error': (
                    'Usa un perfil válido '
                    'y un día entre 7 y 27'
                )
            },
        )

    rows = DAILY[profile]

    score = forecast(
        rows,
        day
    )

    result = {
        'puntuacion': score,
        'alerta': score >= THRESHOLD
    }

    if query.get('revelar') == ['1']:
        result['resultado_ficticio'] = all(
            rows[d][0] < 5
            for d in range(
                day + 1,
                day + 4
            )
        )

    return respond(
        start_response,
        '200 OK',
        result
    )


if __name__ == '__main__':
    with make_server(
        '127.0.0.1',
        8000,
        app
    ) as server:
        print(
            ' http://127.0.0.1:8000 ',
            flush=True
        )
        server.serve_forever()
