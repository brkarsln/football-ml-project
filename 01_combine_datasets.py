import pandas as pd
import numpy as np

PATH_MATCHES    = 'matches.csv'
PATH_ENGINEERED = 'match_level_engineered.csv'
PATH_OUTPUT     = 'training_combined.csv'

# --- matches.csv (2019-20 to 2023-24) ---
df_matches = pd.read_csv(PATH_MATCHES)

df_m = df_matches[[
    'date', 'season', 'team', 'opponent_x', 'venue_x', 'result_x',
    'gf_x', 'ga_x', 'poss', 'xg_x', 'xga',
    'sh', 'sot', 'dist', 'formation', 'round_x'
]].copy()

df_m.rename(columns={
    'opponent_x': 'opponent',
    'venue_x':    'venue',
    'result_x':   'result',
    'gf_x':       'goals_for',
    'ga_x':       'goals_against',
    'poss':       'possession',
    'xg_x':       'xg_for',
    'xga':        'xg_against',
    'sh':         'shots',
    'sot':        'shots_on_target',
    'dist':       'avg_shot_dist',
    'round_x':    'gameweek',
}, inplace=True)

df_m['gameweek'] = df_m['gameweek'].str.extract(r'(\d+)').astype(float)
df_m['season_label'] = df_m['season'].apply(lambda x: f'{int(x)-1}-{str(x)[2:]}')

print(f'matches.csv: {len(df_m)} satır, sezonlar: {sorted(df_m["season_label"].unique())}')

# --- match_level_engineered.csv (2024-25) ---
df_eng = pd.read_csv(PATH_ENGINEERED)

# possession 0-1 formatında, 100 ile çarp
poss_scale = 100 if df_eng['possession_home'].max() <= 1.0 else 1

home_rows = pd.DataFrame({
    'date':             df_eng['date'],
    'season':           2025,
    'season_label':     '2024-25',
    'team':             df_eng['home_team'],
    'opponent':         df_eng['away_team'],
    'venue':            'Home',
    'goals_for':        df_eng['home_score'],
    'goals_against':    df_eng['away_score'],
    'possession':       df_eng['possession_home'] * poss_scale,
    'xg_for':           df_eng['xG_home'],
    'xg_against':       df_eng['xG_away'],
    'shots':            df_eng['shots_home'],
    'shots_on_target':  df_eng['shots_on_target_home'],
    'avg_shot_dist':    np.nan,
    'formation':        np.nan,
    'gameweek':         np.nan,
})

away_rows = pd.DataFrame({
    'date':             df_eng['date'],
    'season':           2025,
    'season_label':     '2024-25',
    'team':             df_eng['away_team'],
    'opponent':         df_eng['home_team'],
    'venue':            'Away',
    'goals_for':        df_eng['away_score'],
    'goals_against':    df_eng['home_score'],
    'possession':       df_eng['possession_away'] * poss_scale,
    'xg_for':           df_eng['xG_away'],
    'xg_against':       df_eng['xG_home'],
    'shots':            df_eng['shots_away'],
    'shots_on_target':  df_eng['shots_on_target_away'],
    'avg_shot_dist':    np.nan,
    'formation':        np.nan,
    'gameweek':         np.nan,
})

df_e = pd.concat([home_rows, away_rows], ignore_index=True)

def calc_result(row):
    if row['goals_for'] > row['goals_against']:
        return 'W'
    elif row['goals_for'] == row['goals_against']:
        return 'D'
    return 'L'

df_e['result'] = df_e.apply(calc_result, axis=1)
print(f'match_level_engineered.csv: {len(df_e)} satır (possession scale x{poss_scale})')

# --- Birleştir ---
COLS = [
    'date', 'season', 'season_label', 'team', 'opponent', 'venue', 'result',
    'goals_for', 'goals_against', 'possession', 'xg_for', 'xg_against',
    'shots', 'shots_on_target', 'avg_shot_dist', 'formation', 'gameweek'
]

df = pd.concat([df_m[COLS], df_e[COLS]], ignore_index=True)
df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
df = df.sort_values(['season', 'date', 'team']).reset_index(drop=True)

df['xg_diff']       = df['xg_for'] - df['xg_against']
df['shot_accuracy'] = (df['shots_on_target'] / df['shots'].replace(0, np.nan)).round(4)
df['points']        = df['result'].map({'W': 3, 'D': 1, 'L': 0})

print(f'\nToplam: {len(df)} satır')
print(df.groupby('season_label').size().to_string())

df.to_csv(PATH_OUTPUT, index=False)
print(f'\nKaydedildi: {PATH_OUTPUT}')
