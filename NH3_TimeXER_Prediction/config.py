"""
config.py
센서 조합 설정값.

Feature index 기준 (5-feature 정규화 배열):
  0: 암모니아[ppm]    (NH3 - 항상 포함, 예측 대상)
  1: 온도[°C]
  2: 습도[%]
  3: 미세먼지[μg/m³]
  4: 대기압[hPa]
"""

CONDITION = 'B'
PRED_LENS = [1, 4, 8]

FEATURE_COMBINATIONS: dict[str, dict] = {
    'c01': {'name': 'NH3',                              'indices': [0]},
    'c02': {'name': 'NH3+온도',                          'indices': [0, 1]},
    'c03': {'name': 'NH3+습도',                          'indices': [0, 2]},
    'c04': {'name': 'NH3+미세먼지',                       'indices': [0, 3]},
    'c05': {'name': 'NH3+대기압',                        'indices': [0, 4]},
    'c06': {'name': 'NH3+온도+습도',                      'indices': [0, 1, 2]},
    'c07': {'name': 'NH3+온도+미세먼지',                   'indices': [0, 1, 3]},
    'c08': {'name': 'NH3+온도+대기압',                    'indices': [0, 1, 4]},
    'c09': {'name': 'NH3+습도+미세먼지',                   'indices': [0, 2, 3]},
    'c10': {'name': 'NH3+습도+대기압',                    'indices': [0, 2, 4]},
    'c11': {'name': 'NH3+미세먼지+대기압',                  'indices': [0, 3, 4]},
    'c12': {'name': 'NH3+온도+습도+미세먼지',               'indices': [0, 1, 2, 3]},
    'c13': {'name': 'NH3+온도+습도+대기압',                'indices': [0, 1, 2, 4]},
    'c14': {'name': 'NH3+온도+미세먼지+대기압',             'indices': [0, 1, 3, 4]},
    'c15': {'name': 'NH3+습도+미세먼지+대기압',             'indices': [0, 2, 3, 4]},
    'c16': {'name': 'NH3+온도+습도+미세먼지+대기압',         'indices': [0, 1, 2, 3, 4]},
}
