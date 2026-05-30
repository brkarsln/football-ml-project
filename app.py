"""
Premier League Taktik Stil Kümeleme & Başarı Tahmini — Streamlit GUI
Bitirme Projesi sunum arayüzü

Çalıştırma:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

# ----------------------------------------------------------------------
# Sayfa ayarları
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="PL Taktik Analiz",
    page_icon="⚽",
    layout="wide",
)

RANDOM_STATE = 42
N_CLUSTERS   = 3
STYLE_COLS   = ['shots', 'shots_on_target', 'shot_accuracy', 'goals_for', 'goals_against']
TARGETS      = ['top6', 'top10', 'relegation']
FEATURES     = ['CSR', 'DSC', 'TSI', 'n_matches',
                'win_rate_z', 'avg_gf_z', 'avg_ga_z', 'goal_diff_z']
SKF          = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

CLUSTER_COLORS = {'Agresif': '#e74c3c', 'Dengeli': '#3498db', 'Defansif': '#2ecc71'}


# ----------------------------------------------------------------------
# Veri & model pipeline (önbellekli — bir kez hesaplanır)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner="Veriler yükleniyor ve model eğitiliyor...")
def run_pipeline():
    # --- Eğitim: matches.csv (2019-24) ---
    df_m = pd.read_csv('matches.csv')
    df_m = df_m[['date', 'season', 'team', 'opponent_x', 'venue_x', 'result_x',
                 'gf_x', 'ga_x', 'sh', 'sot', 'round_x']].copy()
    df_m.rename(columns={
        'opponent_x': 'opponent', 'venue_x': 'venue', 'result_x': 'result',
        'gf_x': 'goals_for', 'ga_x': 'goals_against',
        'sh': 'shots', 'sot': 'shots_on_target', 'round_x': 'gameweek'
    }, inplace=True)
    df_m['gameweek']     = df_m['gameweek'].str.extract(r'(\d+)').astype(float)
    df_m['season_label'] = df_m['season'].apply(lambda x: f'{int(x)-1}-{str(x)[2:]}')
    df_m['date']         = pd.to_datetime(df_m['date'])

    # --- Eğitim: match_level_engineered.csv (2024-25) ---
    df_e = pd.read_csv('match_level_engineered.csv')
    home = pd.DataFrame({
        'date': pd.to_datetime(df_e['date'], dayfirst=True, errors='coerce'),
        'season': 2025, 'season_label': '2024-25',
        'team': df_e['home_team'], 'opponent': df_e['away_team'], 'venue': 'Home',
        'goals_for': df_e['home_score'], 'goals_against': df_e['away_score'],
        'shots': df_e['shots_home'], 'shots_on_target': df_e['shots_on_target_home'],
        'gameweek': np.nan})
    away = pd.DataFrame({
        'date': pd.to_datetime(df_e['date'], dayfirst=True, errors='coerce'),
        'season': 2025, 'season_label': '2024-25',
        'team': df_e['away_team'], 'opponent': df_e['home_team'], 'venue': 'Away',
        'goals_for': df_e['away_score'], 'goals_against': df_e['home_score'],
        'shots': df_e['shots_away'], 'shots_on_target': df_e['shots_on_target_away'],
        'gameweek': np.nan})
    df_e2 = pd.concat([home, away], ignore_index=True)
    df_e2['result'] = df_e2.apply(
        lambda r: 'W' if r.goals_for > r.goals_against
        else ('D' if r.goals_for == r.goals_against else 'L'), axis=1)

    COLS = ['date', 'season', 'season_label', 'team', 'opponent', 'venue', 'result',
            'goals_for', 'goals_against', 'shots', 'shots_on_target', 'gameweek']
    df_train = pd.concat([df_m[COLS], df_e2[COLS]], ignore_index=True)
    df_train = df_train.sort_values(['season', 'date', 'team']).reset_index(drop=True)
    df_train['shot_accuracy'] = (df_train['shots_on_target'] /
                                 df_train['shots'].replace(0, np.nan)).round(4)
    df_train['points'] = df_train['result'].map({'W': 3, 'D': 1, 'L': 0})

    # --- Test: EPL_2526.csv (2025-26) ---
    df_raw = pd.read_csv('EPL_2526.csv')
    home_t = pd.DataFrame({
        'date': pd.to_datetime(df_raw['Date'], dayfirst=True),
        'season': 2526, 'season_label': '2025-26',
        'team': df_raw['HomeTeam'], 'opponent': df_raw['AwayTeam'], 'venue': 'Home',
        'goals_for': df_raw['FTHG'], 'goals_against': df_raw['FTAG'],
        'shots': df_raw['HS'], 'shots_on_target': df_raw['HST'],
        'result': df_raw['FTR'].map({'H': 'W', 'D': 'D', 'A': 'L'})})
    away_t = pd.DataFrame({
        'date': pd.to_datetime(df_raw['Date'], dayfirst=True),
        'season': 2526, 'season_label': '2025-26',
        'team': df_raw['AwayTeam'], 'opponent': df_raw['HomeTeam'], 'venue': 'Away',
        'goals_for': df_raw['FTAG'], 'goals_against': df_raw['FTHG'],
        'shots': df_raw['AS'], 'shots_on_target': df_raw['AST'],
        'result': df_raw['FTR'].map({'H': 'L', 'D': 'D', 'A': 'W'})})
    df_test = pd.concat([home_t, away_t], ignore_index=True)
    df_test = df_test.sort_values(['date', 'team']).reset_index(drop=True)
    df_test['shot_accuracy'] = (df_test['shots_on_target'] /
                                df_test['shots'].replace(0, np.nan)).round(4)
    df_test['points'] = df_test['result'].map({'W': 3, 'D': 1, 'L': 0})

    # --- Optimal k analizi ---
    df_style = df_train[STYLE_COLS].dropna()
    scaler   = StandardScaler()
    X        = scaler.fit_transform(df_style)
    inertias, silhouettes, K_RANGE = [], [], list(range(2, 8))
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, labels))

    # --- K-Means (k=3) ---
    km_final = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    km_final.fit(X)
    df_train.loc[df_style.index, 'cluster'] = km_final.labels_
    df_train['cluster'] = df_train['cluster'].astype('Int64')

    profiles = df_train.groupby('cluster')[STYLE_COLS + ['points']].mean().round(3)
    order = profiles['shots'].sort_values(ascending=False).index.tolist()
    label_map = {order[0]: 'Agresif', order[1]: 'Dengeli', order[2]: 'Defansif'}
    df_train['cluster_name'] = df_train['cluster'].map(label_map)
    profiles['cluster_name'] = pd.Series(label_map)

    # Test setine küme ata
    df_test_style = df_test[STYLE_COLS].fillna(df_test[STYLE_COLS].median())
    X_test = scaler.transform(df_test_style)
    df_test['cluster'] = km_final.predict(X_test)
    df_test['cluster_name'] = df_test['cluster'].map(label_map)

    # --- TSI ---
    def compute_tsi(series):
        c = series.dropna().values
        if len(c) < 2:
            return (np.nan, np.nan, np.nan, len(c))
        csr = (c[1:] != c[:-1]).sum() / (len(c) - 1)
        _, counts = np.unique(c, return_counts=True)
        dsc = counts.max() / len(c)
        tsi = ((1 - csr) + dsc) / 2
        return (round(csr, 4), round(dsc, 4), round(tsi, 4), len(c))

    def tsi_from_df(df, group_cols):
        rows = []
        for keys, grp in df.sort_values(group_cols + ['date']).groupby(group_cols):
            csr, dsc, tsi, n = compute_tsi(grp['cluster'])
            row = dict(zip(group_cols, keys if isinstance(keys, tuple) else [keys]))
            row.update({'CSR': csr, 'DSC': dsc, 'TSI': tsi, 'n_matches': n})
            rows.append(row)
        return pd.DataFrame(rows)

    tsi_train = tsi_from_df(df_train, ['team', 'season_label'])
    tsi_test  = tsi_from_df(df_test, ['team'])
    tsi_test['season_label'] = '2025-26'

    # --- Standings ---
    def make_standings(df):
        s = (df.groupby(['team', 'season_label'])['points'].sum()
             .reset_index().rename(columns={'points': 'total_points'}))
        s['rank']       = s.groupby('season_label')['total_points'].rank(ascending=False, method='min').astype(int)
        s['top6']       = (s['rank'] <= 6).astype(int)
        s['top10']      = (s['rank'] <= 10).astype(int)
        s['relegation'] = (s['rank'] >= 18).astype(int)
        return s

    standings_train = make_standings(df_train)
    standings_test  = make_standings(df_test)

    # --- Performans özellikleri ---
    def make_perf_features(df, group_cols):
        g = df.groupby(group_cols)
        agg = g.agg(
            win_rate=('result', lambda x: round((x == 'W').mean(), 4)),
            avg_gf=('goals_for', 'mean'),
            avg_ga=('goals_against', 'mean'),
        ).reset_index()
        gd = g.apply(lambda x: int(x['goals_for'].sum() - x['goals_against'].sum()),
                     include_groups=False).reset_index()
        gd.columns = group_cols + ['goal_diff']
        return agg.merge(gd, on=group_cols).round(4)

    perf_train = make_perf_features(df_train, ['team', 'season_label'])
    perf_test  = make_perf_features(df_test, ['team'])
    perf_test['season_label'] = '2025-26'

    for col in ['win_rate', 'avg_gf', 'avg_ga', 'goal_diff']:
        mu  = perf_train.groupby('season_label')[col].transform('mean')
        std = perf_train.groupby('season_label')[col].transform('std').replace(0, 1)
        perf_train[f'{col}_z'] = ((perf_train[col] - mu) / std).round(4)
        tr_mu  = perf_train[col].mean()
        tr_std = perf_train[col].std() if perf_train[col].std() > 0 else 1
        perf_test[f'{col}_z'] = ((perf_test[col] - tr_mu) / tr_std).round(4)

    # --- XGBoost ---
    model_df = (tsi_train
                .merge(standings_train, on=['team', 'season_label'])
                .merge(perf_train, on=['team', 'season_label'])
                .dropna(subset=['TSI']))
    X_ml = model_df[FEATURES].values

    models, cv_scores = {}, {}
    for target in TARGETS:
        y = model_df[target].values
        m = XGBClassifier(n_estimators=100, max_depth=3,
                          random_state=RANDOM_STATE, eval_metric='logloss')
        scores = cross_val_score(m, X_ml, y, cv=SKF, scoring='roc_auc')
        m.fit(X_ml, y)
        models[target] = m
        cv_scores[target] = (scores.mean(), scores.std())

    # --- 2025-26 tahmin ---
    test_model = (tsi_test.merge(perf_test, on=['team', 'season_label'])
                  .dropna(subset=['TSI']))
    X_pred = test_model[FEATURES].values
    for target in TARGETS:
        test_model[f'pred_{target}'] = models[target].predict(X_pred)
        test_model[f'prob_{target}'] = models[target].predict_proba(X_pred)[:, 1].round(3)
    result_df = test_model.merge(standings_test, on='team')

    feat_imp = {t: models[t].feature_importances_ for t in TARGETS}

    return dict(
        df_train=df_train, df_test=df_test,
        tsi_train=tsi_train, tsi_test=tsi_test,
        standings_train=standings_train, standings_test=standings_test,
        profiles=profiles, label_map=label_map,
        model_df=model_df, result_df=result_df,
        cv_scores=cv_scores, feat_imp=feat_imp,
        K_RANGE=K_RANGE, inertias=inertias, silhouettes=silhouettes,
        perf_train=perf_train,
    )


D = run_pipeline()


# ----------------------------------------------------------------------
# Başlık
# ----------------------------------------------------------------------
st.title("⚽ Premier League Taktik Stil Kümeleme & Başarı Tahmini")
st.caption("Bitirme Projesi | Eğitim: 2019-20 → 2024-25  •  Test: 2025-26")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Genel Bakış", "🎯 Kümeleme", "📈 TSI", "🔮 2025-26 Tahmin"])


# ======================================================================
# SEKME 1 — GENEL BAKIŞ
# ======================================================================
with tab1:
    st.header("Proje Özeti")
    st.markdown("""
    Bu çalışma Premier League takımlarının **taktik stillerini** maç bazlı
    istatistiklerden öğrenir ve bu stillerin **sezon başarısı** ile ilişkisini
    makine öğrenmesi ile modeller.
    """)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eğitim Maç-Satırı", f"{len(D['df_train']):,}")
    c2.metric("Sezon Sayısı", D['df_train']['season_label'].nunique())
    c3.metric("Test Maçı (2025-26)", f"{len(D['df_test'])//2}")
    c4.metric("Takım (Test)", D['df_test']['team'].nunique())

    st.divider()
    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.subheader("🔬 Metodoloji Akışı")
        st.markdown("""
        1. **Veri Birleştirme** — 6 sezon, takım bazlı maç verisi
        2. **Özellik Vektörü** — şut, isabetli şut, isabet %, atılan/yenilen gol
        3. **K-Means Kümeleme** (k=3) → Agresif / Dengeli / Defansif
        4. **TSI** — Taktik Stil İndeksi (tutarlılık ölçütü)
        5. **Performans Özellikleri** — galibiyet oranı, gol farkı (z-score)
        6. **XGBoost** — Top6 / Top10 / Küme düşme tahmini
        """)
    with col_b:
        st.subheader("📌 Temel Bulgular")
        cv = D['cv_scores']
        st.success(f"**Top 6 tahmini** — ROC-AUC: {cv['top6'][0]:.3f}")
        st.success(f"**Top 10 tahmini** — ROC-AUC: {cv['top10'][0]:.3f}")
        st.success(f"**Küme düşme** — ROC-AUC: {cv['relegation'][0]:.3f}")
        st.info("TSI tek başına başarıyı açıklamaz; takım kalitesi "
                "(galibiyet oranı, gol farkı) gibi değişkenlerle desteklenince "
                "tahmin gücü belirgin artar.")

    st.divider()
    st.subheader("Kullanılan Özellik Vektörü")
    st.code(", ".join(STYLE_COLS), language=None)
    st.caption("Bu özellikler tüm veri setlerinde (2019-2026) ortak olduğu için "
               "seçilmiştir; xG ve topa sahip olma test setinde bulunmadığından "
               "model dışı bırakılmıştır.")


# ======================================================================
# SEKME 2 — KÜMELEME
# ======================================================================
with tab2:
    st.header("K-Means Taktik Stil Kümeleme")

    st.subheader("Optimal Küme Sayısı Seçimi")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.5))
    ax1.plot(D['K_RANGE'], D['inertias'], 'bo-')
    ax1.axvline(3, color='gray', ls='--', alpha=0.6)
    ax1.set_title('Elbow Method'); ax1.set_xlabel('k'); ax1.set_ylabel('Inertia')
    ax2.plot(D['K_RANGE'], D['silhouettes'], 'ro-')
    ax2.axvline(3, color='gray', ls='--', alpha=0.6)
    ax2.set_title('Silhouette Score'); ax2.set_xlabel('k'); ax2.set_ylabel('Score')
    plt.tight_layout()
    st.pyplot(fig)
    st.caption("Dirsek noktası ve silhouette dengesi gözetilerek **k=3** seçilmiştir.")

    st.divider()
    st.subheader("Küme Profilleri")
    prof = D['profiles'].copy()
    prof_disp = prof.set_index('cluster_name')[STYLE_COLS + ['points']]
    st.dataframe(prof_disp.style.format("{:.2f}"), use_container_width=True)

    # Radar chart
    st.subheader("Stil Karşılaştırması (Normalize Radar)")
    radar_cols = STYLE_COLS
    norm = prof_disp[radar_cols].copy()
    norm = (norm - norm.min()) / (norm.max() - norm.min() + 1e-9)
    angles = np.linspace(0, 2 * np.pi, len(radar_cols), endpoint=False).tolist()
    angles += angles[:1]
    fig2, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    for name, row in norm.iterrows():
        vals = row.tolist() + [row.tolist()[0]]
        ax.plot(angles, vals, label=name, color=CLUSTER_COLORS.get(name), linewidth=2)
        ax.fill(angles, vals, alpha=0.1, color=CLUSTER_COLORS.get(name))
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_cols, fontsize=8)
    ax.set_yticklabels([])
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    st.pyplot(fig2)

    st.divider()
    st.subheader("Takım Stil Zaman Çizelgesi")
    teams = sorted(D['df_train']['team'].unique())
    sel_team = st.selectbox("Takım seç", teams,
                            index=teams.index('Manchester City') if 'Manchester City' in teams else 0)
    seasons = sorted(D['df_train'][D['df_train']['team'] == sel_team]['season_label'].unique())
    sel_season = st.selectbox("Sezon seç", seasons, index=len(seasons) - 1)

    sub = D['df_train'][(D['df_train']['team'] == sel_team) &
                        (D['df_train']['season_label'] == sel_season)].sort_values('date')
    if len(sub):
        fig3, ax = plt.subplots(figsize=(11, 2.5))
        colors = [CLUSTER_COLORS.get(n, '#999') for n in sub['cluster_name']]
        ax.scatter(range(len(sub)), sub['cluster_name'], c=colors, s=80, zorder=3)
        ax.plot(range(len(sub)), sub['cluster_name'], color='lightgray', zorder=1)
        ax.set_title(f"{sel_team} — {sel_season}  (maç maç taktik kümesi)")
        ax.set_xlabel("Maç sırası")
        plt.tight_layout()
        st.pyplot(fig3)
        st.caption(f"{len(sub)} maç. Küme dağılımı: " +
                   ", ".join(f"{k}={v}" for k, v in sub['cluster_name'].value_counts().items()))


# ======================================================================
# SEKME 3 — TSI
# ======================================================================
with tab3:
    st.header("TSI — Taktik Stil İndeksi")
    st.latex(r"TSI = \frac{(1 - CSR) + DSC}{2}")
    st.markdown("""
    - **CSR** (Cluster Stability Rate): ardışık maçlar arasında küme değiştirme oranı → düşükse tutarlı
    - **DSC** (Dominant Style Concentration): en sık oynanan kümenin oranı → yüksekse baskın stil
    - **TSI**: yüksek = takım belirli bir taktik kimliğe sahip ve tutarlı
    """)

    st.divider()
    c1, c2 = st.columns(2)
    tsi_uniq = D['tsi_train'].dropna(subset=['TSI'])
    with c1:
        st.subheader("🏆 En Tutarlı (Yüksek TSI)")
        top = tsi_uniq.nlargest(10, 'TSI')[['team', 'season_label', 'TSI']]
        st.dataframe(top, use_container_width=True, hide_index=True)
    with c2:
        st.subheader("🔀 En Tutarsız (Düşük TSI)")
        bot = tsi_uniq.nsmallest(10, 'TSI')[['team', 'season_label', 'TSI']]
        st.dataframe(bot, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("2025-26 Takım TSI Skorları")
    rdf = D['result_df'].sort_values('TSI')
    fig4, ax = plt.subplots(figsize=(10, 7))
    colors = ['#e74c3c' if r >= 18 else '#2ecc71' if r <= 6 else '#3498db'
              for r in rdf['rank']]
    ax.barh(rdf['team'], rdf['TSI'], color=colors)
    ax.axvline(rdf['TSI'].mean(), color='black', ls='--', label='Ortalama')
    ax.set_xlabel("TSI")
    ax.set_title("Yeşil=Top6 • Mavi=Orta • Kırmızı=Küme Düşme")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig4)

    st.info("Dikkat: Burnley gibi küme düşen bir takım yüksek TSI'ye sahip olabilir — "
            "yani tutarlı ama tutarlı şekilde **zayıf**. Bu, TSI'nin tek başına "
            "yeterli olmadığının kanıtıdır.")


# ======================================================================
# SEKME 4 — 2025-26 TAHMİN
# ======================================================================
with tab4:
    st.header("🔮 2025-26 Sezon Tahmini")

    rdf = D['result_df'].copy()

    # Doğruluk skorları
    st.subheader("Model Doğruluğu (Gerçek vs Tahmin)")
    cols = st.columns(3)
    labels = {'top6': 'Top 6', 'top10': 'Top 10', 'relegation': 'Küme Düşme'}
    for col, target in zip(cols, TARGETS):
        acc = (rdf[target] == rdf[f'pred_{target}']).mean()
        cv = D['cv_scores'][target]
        col.metric(f"{labels[target]} Doğruluğu", f"{acc:.0%}",
                   f"ROC-AUC: {cv[0]:.3f}")

    st.divider()
    st.subheader("Tahmin Tablosu")

    def status_icon(row, target):
        if row[target] == 1 and row[f'pred_{target}'] == 1:
            return "✅ Doğru (+)"
        if row[target] == 0 and row[f'pred_{target}'] == 0:
            return "✅ Doğru (-)"
        if row[target] == 0 and row[f'pred_{target}'] == 1:
            return "❌ Yanlış alarm"
        return "❌ Kaçırıldı"

    target_choice = st.radio("Hedef seç", TARGETS,
                             format_func=lambda t: labels[t], horizontal=True)

    disp = rdf.sort_values('rank')[['team', 'rank', 'total_points', 'TSI',
                                    'win_rate', 'goal_diff',
                                    f'prob_{target_choice}']].copy()
    disp['Durum'] = rdf.sort_values('rank').apply(
        lambda r: status_icon(r, target_choice), axis=1).values
    disp.columns = ['Takım', 'Sıra', 'Puan', 'TSI', 'Galibiyet%',
                    'Gol Farkı', 'Olasılık', 'Durum']
    disp['Galibiyet%'] = (disp['Galibiyet%'] * 100).round(0).astype(int)

    def highlight(row):
        if "Yanlış" in row['Durum'] or "Kaçırıldı" in row['Durum']:
            return ['background-color: #fde0e0'] * len(row)
        return ['background-color: #e0f5e0'] * len(row)

    st.dataframe(disp.style.apply(highlight, axis=1).format({'Olasılık': '{:.0%}'}),
                 use_container_width=True, hide_index=True)

    st.divider()
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.subheader("Feature Importance")
        fig5, ax = plt.subplots(figsize=(6, 4))
        imp = D['feat_imp'][target_choice]
        order = np.argsort(imp)
        ax.barh(np.array(FEATURES)[order], imp[order], color='steelblue')
        ax.set_title(f"{labels[target_choice]} — özellik önemi")
        plt.tight_layout()
        st.pyplot(fig5)

    with col_r:
        st.subheader("Takım Sorgula")
        team_sel = st.selectbox("Takım", sorted(rdf['team'].unique()))
        trow = rdf[rdf['team'] == team_sel].iloc[0]
        st.metric("Gerçek Sıra", int(trow['rank']))
        st.metric("Top 6 Olasılığı", f"{trow['prob_top6']:.0%}")
        st.metric("Küme Düşme Olasılığı", f"{trow['prob_relegation']:.0%}")
        if trow['prob_relegation'] > 0.5:
            st.error(f"⚠️ {team_sel} küme düşme riski yüksek!")
        elif trow['prob_top6'] > 0.5:
            st.success(f"⭐ {team_sel} Top 6 adayı!")
        else:
            st.info(f"{team_sel} orta sıra profili.")
