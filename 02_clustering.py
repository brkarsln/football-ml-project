"""
K-Means Kümeleme + Taktik Stil İndeksi (TSI)

Kullanım:
    python 02_clustering.py

Çıktılar:
    training_combined_clustered.csv  -- maç bazlı küme etiketleri
    team_tsi.csv                     -- takım bazlı TSI skorları
    elbow_silhouette.png             -- optimal k grafiği
    cluster_profiles.csv             -- küme ortalama profilleri
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

PATH_INPUT  = 'training_combined.csv'
PATH_OUT    = 'training_combined_clustered.csv'
PATH_TSI    = 'team_tsi.csv'
PATH_PROF   = 'cluster_profiles.csv'
N_CLUSTERS  = 3
RANDOM_STATE = 42

# --- Veri yükle ---
df = pd.read_csv(PATH_INPUT, parse_dates=['date'])
print(f'Yüklendi: {len(df)} satır')

# --- Özellik vektörü ---
FEATURES = ['possession', 'xg_for', 'xg_against', 'shot_accuracy', 'xg_diff']

df_model = df[FEATURES].copy()
df_model['shot_accuracy'] = df_model['shot_accuracy'].fillna(df_model['shot_accuracy'].median())

scaler = StandardScaler()
X = scaler.fit_transform(df_model)

# --- Elbow + Silhouette (k=2..7) ---
inertias, sil_scores, k_range = [], [], range(2, 8)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(k_range, inertias, 'bo-')
axes[0].set_title('Elbow Method')
axes[0].set_xlabel('k')
axes[0].set_ylabel('Inertia')

axes[1].plot(k_range, sil_scores, 'ro-')
axes[1].set_title('Silhouette Score')
axes[1].set_xlabel('k')
axes[1].set_ylabel('Score')

plt.tight_layout()
plt.savefig('elbow_silhouette.png', dpi=150)
plt.close()
print('Grafik kaydedildi: elbow_silhouette.png')

# --- K-Means (k=3) ---
km_final = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
df['cluster'] = km_final.fit_predict(X)

# --- Küme profilleri ---
profile_cols = ['possession', 'xg_for', 'xg_against', 'shot_accuracy', 'xg_diff', 'points']
profiles = df.groupby('cluster')[profile_cols].mean().round(3)
print('\nKüme Ortalama Profilleri:')
print(profiles.to_string())

# Otomatik etiket: possession'a göre sırala
cluster_order = profiles['possession'].sort_values(ascending=False).index.tolist()
label_map = {}
labels_named = ['Possession', 'Balanced', 'Direct']
for i, c in enumerate(cluster_order):
    label_map[c] = labels_named[i]

df['cluster_name'] = df['cluster'].map(label_map)
profiles['cluster_name'] = pd.Series(label_map)
profiles.to_csv(PATH_PROF)
print(f'\nKüme etiketleri: {label_map}')

# --- TSI (Taktik Stil İndeksi) ---
# Her takımın sezon içinde küme değiştirme oranı — düşükse yüksek tutarlılık
def tsi(cluster_series):
    if len(cluster_series) < 2:
        return np.nan
    changes = (cluster_series.values[1:] != cluster_series.values[:-1]).sum()
    return round(1 - changes / (len(cluster_series) - 1), 4)

tsi_df = (
    df.sort_values(['team', 'season', 'date'])
    .groupby(['team', 'season_label'])['cluster']
    .apply(tsi)
    .reset_index()
    .rename(columns={'cluster': 'TSI'})
)

season_avg = tsi_df.groupby('team')['TSI'].mean().round(4).rename('TSI_avg')
tsi_df = tsi_df.merge(season_avg, on='team')
tsi_df.to_csv(PATH_TSI, index=False)

print('\nEn tutarlı 5 takım (ortalama TSI):')
print(tsi_df.drop_duplicates('team').nlargest(5, 'TSI_avg')[['team', 'TSI_avg']].to_string(index=False))

print('\nEn tutarsız 5 takım:')
print(tsi_df.drop_duplicates('team').nsmallest(5, 'TSI_avg')[['team', 'TSI_avg']].to_string(index=False))

# --- Kaydet ---
df.to_csv(PATH_OUT, index=False)
print(f'\nKaydedildi: {PATH_OUT}, {PATH_TSI}')
