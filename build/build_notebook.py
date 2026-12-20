"""Genera notebooks/Progetto_Finale_DS.ipynb (poi eseguito con nbconvert).

Il notebook è la fonte di verità: produce le immagini in presentation/img/ usate nella
presentazione e il riepilogo dei risultati in data/processed/risultati.json.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


# ---------------------------------------------------------------- 0. Obiettivo
md("""
# Progetto Finale Data Science — Soddisfazione dei passeggeri di una compagnia aerea

**Autrice:** Giulia De Marco · **Master:** Data Science, Analytics & AI — start2impact

## Obiettivo

La compagnia vuole capire **cosa rende soddisfatto un passeggero** per ottimizzare i servizi in volo e a
terra. Il compito è una **classificazione binaria**: dato un passeggero (profilo, volo, voti ai servizi,
ritardi) prevedere se sarà *satisfied* oppure *neutral or dissatisfied*.

Il notebook segue la traccia del brief, un punto alla volta:

| # | Fase | Sezione |
|---|------|---------|
| 1 | Divisione train/test, prima di qualunque analisi | §3 |
| 2 | EDA: qualità, mancanti, bilanciamento, categoriche, outlier, scaling | §4–§6 |
| 3 | Correlazione, multicollinearità e selezione delle feature (Chi², Mutual Information, T-test) | §7–§8 |
| 4 | Scelta delle metriche | §9 |
| 5 | Strada 1 (tutte le feature) e strada 2 (3–4 feature dal T-test): spot check, grid search, test | §10–§11 |
| 6 | Confronto finale e discussione | §12–§13 |

**Domanda a cui rispondo alla fine:** quale modello prevede meglio la soddisfazione, quanto è affidabile
sul test set e **su quali servizi conviene investire**.
""")

# ---------------------------------------------------------------- 1. Import
md("## 1. Import e configurazione")
code("""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve,
                             classification_report)

import sys
sys.path.insert(0, str(Path('..') / 'src'))          # libreria personale di EDA (copia locale)
from eda_toolkit import describe_distribution, cohens_d, rank_biserial_correlation, cramers_v
from eda_toolkit.stats_tests import run_chi_square_independence
from eda_toolkit.inference import confidence_interval_proportion
from eda_toolkit.validation import practical_significance_report, expected_false_positives

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='A worker stopped')   # avviso innocuo di joblib in parallelo
SEED = 42                       # riproducibilità di split, cross-validation e modelli
ROOT = Path('..')
RAW = ROOT / 'data' / 'raw' / 'airline_satisfaction'
OUT = ROOT / 'data' / 'processed'
IMG = ROOT / 'presentation' / 'img'
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style='whitegrid', palette='deep')
plt.rcParams.update({'figure.figsize': (10, 4.5), 'figure.dpi': 110, 'axes.titleweight': 'bold'})
COL = {0: '#9aa5b1', 1: '#1f3a93'}                     # 0 = non soddisfatto, 1 = soddisfatto
ETICHETTE = {0: 'Neutrale o insoddisfatto', 1: 'Soddisfatto'}
RISULTATI = {}                                         # numeri chiave, salvati in fondo

def salva(fig, nome):
    \"\"\"Salva il grafico anche per la presentazione PDF.\"\"\"
    fig.savefig(IMG / f'{nome}.png', bbox_inches='tight', dpi=160)
""")

# ---------------------------------------------------------------- 2. Caricamento
md("""
## 2. Caricamento dei dati

Fonte: cartella Google Drive del brief (scaricata il 01/10/2026), salvata senza modifiche in
`data/raw/airline_satisfaction/`. Contiene due file, `train.csv` e `test.csv`, con le stesse 25 colonne.

Il brief chiede di **dividere io il dataset** come primo passo. Per questo unisco i due file in un unico
dataset e rifaccio lo split, così controllo la proporzione, la stratificazione e il seme. Tolgo subito
due colonne che non descrivono il passeggero: `Unnamed: 0` (indice di riga salvato nel CSV) e `id`
(codice identificativo: non ha significato predittivo e un modello potrebbe solo memorizzarlo).
""")
code("""
parti = {nome: pd.read_csv(RAW / f'{nome}.csv') for nome in ['train', 'test']}
for nome, d in parti.items():
    print(f'{nome}.csv: {d.shape[0]:,} righe × {d.shape[1]} colonne')

df = pd.concat(parti.values(), ignore_index=True)
print('id duplicati fra i due file:', df['id'].duplicated().sum())
df = df.drop(columns=['Unnamed: 0', 'id'])
print('Dataset unito:', df.shape)
df.head()
""")
code("df.info()")
md("""
Le colonne si dividono in quattro gruppi:

- **profilo del passeggero**: `Gender`, `Customer Type` (fedele o no), `Age`;
- **viaggio**: `Type of Travel` (lavoro o personale), `Class`, `Flight Distance`;
- **14 voti ai servizi** su scala 0–5 (wifi, imbarco online, comfort del sedile, pulizia…);
- **ritardi** in partenza e in arrivo, in minuti.

Il target è `satisfaction`. Lo trasformo in 0/1: **1 = satisfied**, 0 = neutral or dissatisfied.
""")
code("""
TARGET = 'soddisfatto'
df[TARGET] = (df['satisfaction'] == 'satisfied').astype(int)
df = df.drop(columns='satisfaction')
CATEGORICHE = ['Gender', 'Customer Type', 'Type of Travel', 'Class']
CONTINUE = ['Age', 'Flight Distance', 'Departure Delay in Minutes', 'Arrival Delay in Minutes']
VOTI = [c for c in df.columns if c not in CATEGORICHE + CONTINUE + [TARGET]]
print(len(CATEGORICHE), 'categoriche ·', len(CONTINUE), 'continue ·', len(VOTI), 'voti')
""")

# ---------------------------------------------------------------- 3. Split
md("""
## 3. Divisione in training e test set

Divido **prima di guardare i dati**: tutto ciò che imparo dal dataset (mediane per imputare, medie e
deviazioni per standardizzare, feature più importanti, iperparametri) deve venire solo dal training set.
Il test set resta chiuso fino alla valutazione finale e simula i passeggeri futuri, che il modello non ha
mai visto.

- **80% training / 20% test**: con quasi 130 mila righe anche il 20% (≈ 26 mila) basta a stimare
  l'accuracy con un margine di pochi decimi di punto.
- **`stratify`**: mantiene la stessa quota di soddisfatti nelle due parti.
- **`random_state = 42`**: lo split è riproducibile.

| Analisi | Su quale parte | Perché |
|---|---|---|
| Qualità, mancanti, duplicati | tutto il dataset (solo conteggi) | sapere cosa troverò anche nel test, senza imparare nulla da lì |
| Bilanciamento | train e test | verificare che lo split stratificato abbia funzionato |
| Distribuzioni, outlier, correlazioni, feature selection | **solo train** | sono scelte di modellazione: se le facessi su tutto, il test non sarebbe più "nuovo" |
| Imputazione e standardizzazione | **fit sul train**, applicate al test | stesso motivo: mediana, media e deviazione si stimano sul train |
| Spot check e grid search | **solo train**, in cross-validation | il test non deve guidare la scelta del modello |
| Valutazione finale | **solo test** | stima onesta su dati mai visti |
""")
code("""
train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
print(f'Training: {len(train):,} righe · Test: {len(test):,} righe')
""")

# ---------------------------------------------------------------- 4. Qualità
md("""
## 4. Controlli di qualità

### 4.1 Duplicati e valori mancanti
""")
code("""
print('Righe duplicate (tutto il dataset):', df.duplicated().sum())
mancanti = pd.DataFrame({'train': train.isna().sum(), 'test': test.isna().sum()})
mancanti = mancanti[mancanti.sum(axis=1) > 0]
mancanti['% train'] = (mancanti['train'] / len(train) * 100).round(2)
mancanti
""")
code("""
# Chi ha il ritardo in arrivo mancante: è un gruppo particolare?
manca = train['Arrival Delay in Minutes'].isna()
print('Quota di soddisfatti con ritardo mancante:', round(train.loc[manca, TARGET].mean(), 3),
      '| senza:', round(train.loc[~manca, TARGET].mean(), 3))
# Test χ² di indipendenza fra "dato mancante" e target (H0: la mancanza non dipende dalla soddisfazione)
chi_mancanti = run_chi_square_independence(train.assign(mancante=manca), 'mancante', TARGET)
print(f'χ² mancante × target: p = {chi_mancanti.p_value:.3f}')
print('Quota di mancanti per classe:', train.groupby('Class')['Arrival Delay in Minutes']
      .apply(lambda s: round(s.isna().mean() * 100, 2)).to_dict())
print('Ritardo in partenza mediano con arrivo mancante:', train.loc[manca, 'Departure Delay in Minutes'].median())
print('Correlazione ritardo partenza / arrivo:',
      round(train[['Departure Delay in Minutes', 'Arrival Delay in Minutes']].corr().iloc[0, 1], 3))
""")
md("""
**Valori mancanti.** Solo una colonna ne ha: `Arrival Delay in Minutes`, con lo 0,3% di valori mancanti
nel train (e nella stessa proporzione nel test). I passeggeri con il dato mancante non sono diversi dagli
altri per quota di soddisfatti (test χ² di indipendenza: p = 0,79) e la quota di mancanti è la stessa in
ogni classe (0,3%): non ho elementi per dire che la mancanza dipenda dal passeggero, e la tratto come
casuale.

Le alternative erano tre:

1. **eliminare le righe**: perderei poche centinaia di righe su più di 100 mila, ma dovrei farlo anche
   nel test, dove invece voglio un modello capace di prevedere su ogni passeggero;
2. **eliminare la colonna**: è quasi una copia del ritardo in partenza (correlazione 0,96), però la
   correlazione non è 1 e la decisione su cosa tenere la prendo dopo, in §7;
3. **imputare con la mediana del train** ✔: la distribuzione dei ritardi è molto asimmetrica (metà dei
   voli è in orario, pochi hanno ore di ritardo), quindi la mediana (0 minuti) rappresenta il
   passeggero tipico meglio della media, che è spinta in alto dai ritardi lunghi.

L'imputazione la stimo sul train e la applico al test in §6.
""")
md("### 4.2 Domini dei valori")
code("""
for c in CATEGORICHE:
    print(c, dict(train[c].value_counts()))
voti_zero = (train[VOTI] == 0).mean().sort_values(ascending=False)
print('\\nQuota di voti = 0 per servizio (train):')
print((voti_zero[voti_zero > 0] * 100).round(2).to_string())
train[CONTINUE].describe().round(1)
""")
md("""
Le categoriche non hanno valori anomali o scritti in modi diversi. Nei **voti** compare lo **0**, che
non è un voto (la scala è 1–5) ma "servizio non valutato o non applicabile": riguarda soprattutto la
comodità dell'orario (5%), la prenotazione online (4%) e il wifi (3%). Lo lascio come valore a sé: è
un'informazione (chi non usa il wifi non lo può giudicare) e per i modelli ad albero è un livello come
gli altri. Età (7–85 anni) e distanza (31–4.983 miglia) sono plausibili.
""")

# ---------------------------------------------------------------- 5. EDA
md("""
## 5. Analisi esplorativa (sul training set)

### 5.1 Il dataset è bilanciato?
""")
code("""
bil = pd.DataFrame({'train': train[TARGET].value_counts(normalize=True),
                    'test': test[TARGET].value_counts(normalize=True)}).rename(index=ETICHETTE)
print((bil * 100).round(2))

fig, ax = plt.subplots(figsize=(7, 3.2))
quote = train[TARGET].value_counts(normalize=True).sort_index()
ax.barh([ETICHETTE[i] for i in quote.index], quote.values, color=[COL[i] for i in quote.index])
for i, v in enumerate(quote.values):
    ax.text(v + 0.01, i, f'{v:.1%}', va='center')
ax.set(title='Bilanciamento del target (training set)', xlabel='Quota dei passeggeri', xlim=(0, 0.7))
ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
plt.tight_layout(); salva(fig, 'bilanciamento'); plt.show()
RISULTATI['quota_soddisfatti'] = float(train[TARGET].mean())
""")
md("""
Il dataset è **moderatamente sbilanciato**: 57% neutrali o insoddisfatti, 43% soddisfatti. Lo
sbilanciamento è lieve, quindi non serve ribilanciare (oversampling, undersampling, pesi), ma ha due
conseguenze:

- la **baseline** da battere non è il 50%: un modello che risponde sempre "insoddisfatto" avrebbe già il
  57% di accuracy;
- uso la **cross-validation stratificata**, così ogni fold mantiene la stessa proporzione.

Lo split stratificato ha funzionato: le quote di train e test coincidono fino al secondo decimale.
""")
md("### 5.2 Variabili categoriche e soddisfazione")
code("""
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for a, c in zip(ax, CATEGORICHE):
    quota = train.groupby(c)[TARGET].mean().sort_values()
    a.bar(quota.index, quota.values, color='#1f3a93')
    for i, v in enumerate(quota.values):
        a.text(i, v + 0.02, f'{v:.0%}', ha='center', fontsize=9)
    a.set(title=c, ylim=(0, 1), xlabel='')
    a.tick_params(axis='x', labelsize=8)
ax[0].set_ylabel('Quota di soddisfatti')
ax[0].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
fig.suptitle('Quota di soddisfatti per variabile categorica', fontweight='bold', y=1.03)
plt.tight_layout(); salva(fig, 'categoriche'); plt.show()
""")
code("""
# Le due categoriche più forti, insieme
seg = pd.crosstab(train['Class'], train['Type of Travel'], values=train[TARGET], aggfunc='mean')
peso = pd.crosstab(train['Class'], train['Type of Travel'], normalize='all')
print('Quota di soddisfatti per classe e tipo di viaggio:')
print((seg * 100).round(1))
print('\\nPeso di ogni segmento sul totale dei passeggeri:')
print((peso * 100).round(1))
RISULTATI['soddisfatti_business_lavoro'] = float(seg.loc['Business', 'Business travel'])
RISULTATI['soddisfatti_eco_personale'] = float(seg.loc['Eco', 'Personal Travel'])
""")
md("""
Tre delle quattro categoriche separano bene le classi:

- **Classe**: in Business è soddisfatto il 69% dei passeggeri, in Eco il 19%, in Eco Plus il 24%;
- **Tipo di viaggio**: chi viaggia per lavoro è soddisfatto molto più spesso di chi viaggia per motivi
  personali (58% contro 10%);
- **Tipo di cliente**: i clienti fedeli sono più soddisfatti dei non fedeli (48% contro 24%);
- **Genere**: nessuna differenza rilevante.

Incrociando classe e tipo di viaggio emerge un risultato che le due variabili da sole non mostrano:
**chi viaggia per motivi personali è insoddisfatto in ogni classe**, anche in Business (11% di
soddisfatti, contro il 72% di chi in Business viaggia per lavoro). Il segmento più grande dei non
soddisfatti è il viaggiatore per motivi personali in Eco: un quarto di tutti i passeggeri, soddisfatto
in un caso su 10.

**Come tratto le categoriche.** Sono tutte e quattro a pochi livelli, quindi non serve un encoding
complesso:

- `Gender`, `Customer Type` e `Type of Travel` sono **binarie** → le codifico 0/1;
- `Class` ha un **ordine naturale** (Eco < Eco Plus < Business) → codifica **ordinale** 0/1/2. Un
  one-hot aggiungerebbe colonne senza vantaggio per gli alberi, e perderebbe l'ordine.
""")
md("### 5.3 Voti ai servizi")
code("""
media_voti = train.groupby(TARGET)[VOTI].mean().T.rename(columns=ETICHETTE)
media_voti['differenza'] = media_voti['Soddisfatto'] - media_voti['Neutrale o insoddisfatto']
media_voti = media_voti.sort_values('differenza')

fig, ax = plt.subplots(figsize=(10, 5.6))
y = np.arange(len(media_voti))
for k, nome in ETICHETTE.items():
    ax.scatter(media_voti[nome], y, color=COL[k], s=60, label=nome, zorder=3)
ax.hlines(y, media_voti['Neutrale o insoddisfatto'], media_voti['Soddisfatto'], color='#cbd2d9', lw=3)
ax.set_yticks(y, media_voti.index)
ax.set(title='Voto medio per servizio: soddisfatti contro neutrali o insoddisfatti',
       xlabel='Voto medio (0–5)', xlim=(1.5, 4.5))
ax.legend(loc='lower right')
plt.tight_layout(); salva(fig, 'voti'); plt.show()
media_voti.round(2)
""")
md("""
I soddisfatti danno voti più alti a quasi tutti i servizi, ma la distanza cambia molto: è massima per
**imbarco online** (+1,4 punti), **intrattenimento** (+1,1) e **comfort del sedile** (+0,9), nulla per la
**posizione del gate** e addirittura leggermente negativa per la **comodità dell'orario**. I servizi in
alto nel grafico sono quelli in cui investire sposterebbe la soddisfazione; quelli in fondo contano poco.
La media però nasconde le relazioni non lineari: il wifi, qui a metà classifica, lo riprendo in §8 e §11.
""")
md("""
### 5.4 Variabili continue e outlier

Cerco gli outlier solo sulle quattro variabili continue: i voti sono su una scala chiusa 0–5 e le
categoriche sono codici, quindi lì un valore "estremo" non esiste. Uso tre metodi:

- **regola IQR** (fuori da Q1 − 1,5·IQR, Q3 + 1,5·IQR), variabile per variabile;
- **z-score** > 3, variabile per variabile;
- due metodi **basati su modello**, multivariati: **Isolation Forest** e **Local Outlier Factor**, sulle
  feature numeriche standardizzate, con le impostazioni predefinite.
""")
code("""
def quota_iqr(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr))

outlier = pd.DataFrame({
    'IQR %': [quota_iqr(train[c]).mean() * 100 for c in CONTINUE],
    'z-score>3 %': [(np.abs(stats.zscore(train[c], nan_policy='omit')) > 3).mean() * 100 for c in CONTINUE],
    'max': [train[c].max() for c in CONTINUE],
}, index=CONTINUE).round(2)
riga_iqr = np.column_stack([quota_iqr(train[c]) for c in CONTINUE]).any(axis=1)
forma = describe_distribution(train, CONTINUE).set_index('column_name')
print(forma[['mean', 'median', 'std', 'skewness', 'excess_kurtosis', 'shape']].round(2).to_string(), '\\n')
print(f'Righe con almeno un outlier IQR: {riga_iqr.mean():.1%}')
print('Voli in orario (ritardo partenza = 0):', f"{(train['Departure Delay in Minutes'] == 0).mean():.1%}")
outlier
""")
code("""
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for a, c in zip(ax, CONTINUE):
    sns.boxplot(data=train, x=TARGET, y=c, ax=a, palette=[COL[0], COL[1]], fliersize=1.5, hue=TARGET,
                legend=False)
    a.set(title=c.replace(' in Minutes', ' (min)'), xlabel='', ylabel='')
    a.set_xticks([0, 1], ['Non sodd.', 'Sodd.'])
    if 'Delay' in c:
        a.set_yscale('symlog')
fig.suptitle('Variabili continue per classe (ritardi in scala logaritmica)', fontweight='bold', y=1.03)
plt.tight_layout(); salva(fig, 'outlier'); plt.show()
""")
code("""
# Metodi basati su modello, sulle feature numeriche standardizzate (un campione di 20 mila righe per LOF)
num = train[CONTINUE + VOTI].fillna(train[CONTINUE + VOTI].median())
num_std = StandardScaler().fit_transform(num)
iso = IsolationForest(contamination='auto', random_state=SEED).fit(num_std)
quota_iso = (iso.predict(num_std) == -1).mean()
camp = np.random.default_rng(SEED).choice(len(num_std), 20_000, replace=False)
quota_lof = (LocalOutlierFactor(n_neighbors=20).fit_predict(num_std[camp]) == -1).mean()
print(f'Isolation Forest (contamination="auto"): {quota_iso:.1%} delle righe')
print(f'Local Outlier Factor (default): {quota_lof:.1%} delle righe')
RISULTATI['outlier_iqr_righe'] = float(riga_iqr.mean())
""")
code("""
# Prova pratica: togliere gli outlier IQR dal training cambia l'accuracy di un modello?
X_prova = train[CONTINUE + VOTI].fillna(0)
cv_prova = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rf_prova = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
acc_con = cross_val_score(rf_prova, X_prova, train[TARGET], cv=cv_prova, scoring='accuracy').mean()
acc_senza = cross_val_score(rf_prova, X_prova[~riga_iqr], train.loc[~riga_iqr, TARGET], cv=cv_prova,
                            scoring='accuracy').mean()
print(f'Random Forest in CV, con gli outlier: {acc_con:.4f} · senza: {acc_senza:.4f}')
""")
md("""
**Ci sono outlier? Sì, ma non sono errori.**

- **Età**: nessun outlier. **Distanza**: circa il 2% oltre la soglia IQR, voli lunghi ma reali (fino a
  ~5.000 miglia).
- **Ritardi**: 13–14% di outlier IQR. La soglia però è bassa perché più della metà dei voli parte in
  orario (Q1 = 0): un ritardo di un'ora finisce già "fuori". Con lo z-score, che guarda solo i casi
  davvero estremi, gli outlier scendono al 2%.
- **Attenzione allo z-score**: la regola "oltre 3 deviazioni standard" presuppone una distribuzione
  circa normale, dove fuori resta lo 0,3%. I ritardi sono tutt'altro: asimmetria ≈ 6,8 e curtosi
  in eccesso ≈ 100, media 15 minuti contro una mediana di 0. Senza ipotesi di normalità vale solo la
  disuguaglianza di Chebyshev: oltre 3 deviazioni standard può cadere al massimo 1/9 ≈ 11% dei dati. Il 2%
  osservato sta nel limite: è la coda lunga di una distribuzione asimmetrica, non una serie di errori.
- In totale circa il **18% delle righe** ha almeno un outlier IQR.
- I due metodi basati su modello danno risposte opposte: Isolation Forest segnala il 39% delle righe,
  Local Outlier Factor lo 0,3%. Il motivo è che 14 colonne su 18 sono voti interi su 6 livelli: per
  Isolation Forest ogni combinazione rara di voti è "isolata", mentre per LOF ogni passeggero ha molti
  vicini identici e quindi nessuno sembra anomalo. Per usarli dovrei fissare io la quota di
  contaminazione, cioè decidere in anticipo la risposta. Su questo dataset li considero non affidabili.

**Decisione: tengo tutte le righe.** Un ritardo di tre ore è un evento reale, ed è proprio il tipo di
volo su cui la compagnia vuole sapere come reagisce il passeggero. Eliminarli dal train vorrebbe dire
insegnare al modello un mondo senza ritardi lunghi, che poi incontrerebbe nel test. La prova pratica lo
conferma: senza gli outlier l'accuracy in cross-validation resta praticamente la stessa (e sarebbe
stimata su un campione più facile). I modelli migliori del progetto sono ad albero, che dividono per
soglie e non risentono dei valori estremi.
""")

# ---------------------------------------------------------------- 6. Preparazione
md("""
## 6. Preparazione: imputazione, encoding e standardizzazione

Tutte le trasformazioni si stimano **sul train** e si applicano uguali al test:

1. imputazione del ritardo in arrivo con la **mediana del train**;
2. encoding binario e ordinale delle categoriche (§5.2): non impara niente dai dati, quindi non c'è
   rischio di leakage;
3. **standardizzazione** con `StandardScaler`, **esclusa la colonna target**.
""")
code("""
MEDIANA_RITARDO = train['Arrival Delay in Minutes'].median()     # stimata solo sul train
CODIFICHE = {
    'Gender': {'Male': 0, 'Female': 1},
    'Customer Type': {'disloyal Customer': 0, 'Loyal Customer': 1},
    'Type of Travel': {'Personal Travel': 0, 'Business travel': 1},
    'Class': {'Eco': 0, 'Eco Plus': 1, 'Business': 2},            # ordinale
}

def prepara(d):
    d = d.copy()
    d['Arrival Delay in Minutes'] = d['Arrival Delay in Minutes'].fillna(MEDIANA_RITARDO)
    for col, mappa in CODIFICHE.items():
        d[col] = d[col].map(mappa)
    return d.drop(columns=TARGET), d[TARGET]

X_train, y_train = prepara(train)
X_test, y_test = prepara(test)
print('Mediana usata per imputare:', MEDIANA_RITARDO)
print('Mancanti residui:', int(X_train.isna().sum().sum()), '/', int(X_test.isna().sum().sum()))
print('Feature:', X_train.shape[1])
X_train.describe().T[['mean', 'std', 'min', 'max']].round(1)
""")
md("""
**Serve standardizzare?** Sì, per una parte dei modelli. Le scale sono molto diverse: i voti vanno da 0 a
5, la distanza fino a quasi 5.000, i ritardi fino a più di 1.500 minuti.

- **KNN** misura distanze: senza standardizzazione la distanza sarebbe decisa quasi solo da distanza di
  volo e ritardi;
- **regressione logistica** converge meglio e i suoi coefficienti diventano confrontabili;
- **alberi, Random Forest e AdaBoost** dividono per soglie su una feature alla volta, quindi sono
  indifferenti alla scala.

Per non sbagliare metto lo `StandardScaler` **dentro una `Pipeline`** insieme al modello. Così, in ogni
fold della cross-validation, media e deviazione vengono stimate solo sulla parte di addestramento del
fold, e la parte di validazione resta davvero "nuova". Lo scaler riceve solo `X`, mai la colonna target.
""")

# ---------------------------------------------------------------- 7. Correlazioni
md("## 7. Correlazioni e multicollinearità (training set)")
code("""
corr = X_train.assign(**{TARGET: y_train}).corr()
fig, ax = plt.subplots(figsize=(12, 10))
maschera = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=maschera, cmap='RdBu_r', center=0, vmin=-1, vmax=1, annot=True, fmt='.1f',
            annot_kws={'size': 7}, cbar_kws={'shrink': 0.6}, ax=ax)
ax.set_title('Matrice di correlazione (Pearson), training set')
plt.tight_layout(); salva(fig, 'correlazione'); plt.show()

coppie = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
coppie = coppie.drop(index=[p for p in coppie.index if TARGET in p])
print('Coppie di feature con |r| > 0,6:')
print(coppie[coppie.abs() > 0.6].sort_values(ascending=False).round(3).to_string())
print('\\nCorrelazione con il target:')
print(corr[TARGET].drop(TARGET).sort_values(ascending=False).round(3).to_string())
""")
code("""
# Controprova multivariata: Variance Inflation Factor (VIF > 10 = multicollinearità forte)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
Xc = add_constant(X_train)
vif = pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])],
                index=X_train.columns).sort_values(ascending=False)
vif.round(2).head(8)
""")
md("""
**Multicollinearità.** Nessuna coppia ha correlazione uguale a 1, quindi non c'è multicollinearità
perfetta. C'è però una coppia **quasi** collineare: **ritardo in partenza e ritardo in arrivo
(r = 0,96)**, ovvio perché un volo che parte tardi arriva tardi. Le altre correlazioni forti (0,6–0,7)
sono fra voti a servizi vicini: wifi e prenotazione online, pulizia con cibo, sedile e intrattenimento.
Segnalano un "giudizio complessivo" del passeggero sull'esperienza a bordo, non dati ridondanti.

Cosa faccio:

- per gli **alberi** la collinearità non è un problema di accuratezza (al massimo divide l'importanza fra
  le due variabili);
- per la **regressione logistica** renderebbe instabili i coefficienti dei due ritardi, ma qui la uso solo
  per prevedere, non per interpretare i coefficienti.

Il **VIF** conferma il quadro: i due ritardi hanno VIF ≈ 12,5, sopra la soglia di 10 che indica
multicollinearità forte; tutte le altre feature stanno sotto 4.

Quindi nella strada 1 tengo entrambi i ritardi. La domanda vera, quali variabili servono, la affronto con
i test della sezione successiva.

**Correlazione con il target.** Le più correlate con la soddisfazione sono imbarco online (0,50), classe
(0,49), tipo di viaggio (0,45) e intrattenimento (0,40). Genere, posizione del gate e ritardi sono vicini
a zero. La correlazione di Pearson però misura solo relazioni lineari: per questo la completo con i test.
""")

# ---------------------------------------------------------------- 8. Feature selection
md("""
## 8. Quali feature servono? Chi², Mutual Information e T-test

Tre test con logiche diverse, tutti calcolati sul training set:

| Test | Cosa misura | Note |
|---|---|---|
| **Chi²** (`chi2`) | dipendenza fra una feature non negativa e la classe | richiede valori ≥ 0: lo calcolo dopo un `MinMaxScaler` (0–1) |
| **Mutual Information** (`mutual_info_classif`) | quanta informazione sulla classe porta la feature, anche se la relazione non è lineare | 0 = indipendenti; dichiaro quali feature sono discrete |
| **T-test** di Welch (`ttest_ind`) | se la media della feature è diversa fra soddisfatti e non | non assume varianze uguali nei due gruppi |
""")
code("""
chi_stat, chi_p = chi2(MinMaxScaler().fit_transform(X_train), y_train)
discrete = [c not in CONTINUE for c in X_train.columns]
mi = mutual_info_classif(X_train, y_train, discrete_features=discrete, random_state=SEED)
t_test = [stats.ttest_ind(X_train.loc[y_train == 1, c], X_train.loc[y_train == 0, c], equal_var=False)
          for c in X_train.columns]

sel = pd.DataFrame({
    'chi2': chi_stat, 'p_chi2': chi_p, 'mutual_info': mi,
    't': [r.statistic for r in t_test], 'p_t': [r.pvalue for r in t_test],
}, index=X_train.columns)
sel['|t|'] = sel['t'].abs()
for col in ['chi2', 'mutual_info', '|t|']:
    sel[f'rank_{col}'] = sel[col].rank(ascending=False).astype(int)
sel = sel.sort_values('rank_|t|')
pd.options.display.float_format = '{:.4g}'.format
sel
""")
code("""
ALFA = 0.05
soglia_bonf = ALFA / len(sel)
print(f'Feature con p-value del T-test < {ALFA}: {(sel["p_t"] < ALFA).sum()} su {len(sel)}')
print(f'Con correzione di Bonferroni (p < {soglia_bonf:.4f}): {(sel["p_t"] < soglia_bonf).sum()}')
print(f'Feature con p = 0 (sotto la precisione della macchina): {(sel["p_t"] == 0).sum()}')
print('Non significative:', sel.index[sel['p_t'] >= ALFA].tolist())
print(f'Falsi positivi attesi per puro caso su {len(sel)} test a α = 0,05: {expected_false_positives(len(sel)):.1f}')
""")
md("""
**Il p-value non basta: serve la dimensione dell'effetto.** Il T-test chiesto dal brief confronta le medie,
ma non tutte le feature sono numeri su cui una media ha senso. Accanto al T-test calcolo quindi, per ogni
feature, il test adatto al suo tipo di dato e una misura di **effect size**, che a differenza del p-value
non cresce con il numero di righe:

| Tipo di feature | Test | Effect size | Effetto "piccolo" da |
|---|---|---|---|
| Categoriche (genere, cliente, viaggio, classe) | χ² di indipendenza sulla tabella di contingenza | V di Cramér | 0,1 |
| Voti 0–5 (ordinali) | Mann-Whitney | correlazione rank-biserial | 0,1 |
| Continue (età, distanza, ritardi) | T-test di Welch | d di Cohen | 0,2 |
""")
code("""
righe = []
for c in CATEGORICHE:
    tab = pd.crosstab(train[c], train[TARGET])
    righe.append((c, 'χ² indipendenza', run_chi_square_independence(train, c, TARGET).p_value,
                  'V di Cramér', cramers_v(tab)))
for c in VOTI:
    a, b = train.loc[train[TARGET] == 1, c], train.loc[train[TARGET] == 0, c]
    righe.append((c, 'Mann-Whitney', stats.mannwhitneyu(a, b).pvalue, 'rank-biserial',
                  rank_biserial_correlation(a, b)))
for c in CONTINUE:
    a, b = X_train.loc[y_train == 1, c], X_train.loc[y_train == 0, c]
    righe.append((c, 'Welch', stats.ttest_ind(a, b, equal_var=False).pvalue, 'd di Cohen', cohens_d(a, b)))
effetti = pd.DataFrame(righe, columns=['feature', 'test', 'p_value', 'misura', 'effetto'])
effetti['|effetto|'] = effetti['effetto'].abs()
effetti = effetti.sort_values('|effetto|', ascending=False).reset_index(drop=True)
effetti
""")
code("""
# Significatività e rilevanza insieme, per tre casi tipici (d di Cohen, soglia di rilevanza 0,2)
for c in ['Online boarding', 'Departure Delay in Minutes', 'Gate location']:
    a, b = X_train.loc[y_train == 1, c], X_train.loc[y_train == 0, c]
    v = practical_significance_report(stats.ttest_ind(a, b, equal_var=False).pvalue, cohens_d(a, b),
                                      n_per_group=min(len(a), len(b)))
    print(f'{c:<28} d = {v.effect_size:+.2f} · {v.verdict}')
""")
md("""
La tabella mette in ordine le feature per **quanto** separano i due gruppi:

- **effetti grandi**: imbarco online, distanza di volo, classe, intrattenimento, tipo di viaggio;
- **effetti trascurabili, anche se "significativi"**: ritardi (d ≈ −0,1), comodità dell'orario, genere (V = 0,01).
  Il ritardo in partenza ha p ≈ 0 ma un effetto sotto la soglia del "piccolo": con 100 mila righe anche una
  differenza inutile diventa significativa;
- la **posizione del gate** non è significativa, ma non per mancanza di dati: l'effetto è praticamente
  zero (0,004).

Le tre misure appartengono a famiglie diverse e non si confrontano alla pari fra un gruppo e l'altro: la
distanza di volo è prima con d = 0,63 (effetto medio), ma l'imbarco online, misurato con lo stesso d di
Cohen, arriva a 1,17. Dentro ogni famiglia, l'ordine coincide con quello del |t|: a parità di numerosità
il |t| cresce con la dimensione dell'effetto. La scelta delle 4 feature della strada 2 regge quindi anche guardando l'effect size. Due
avvertenze sui test del brief:

- applicato a `Class` codificata 0/1/2 o ai voti, il T-test confronta medie di codici: funziona come
  graduatoria, ma per quelle feature il test corretto è quello in tabella;
- `chi2` di scikit-learn non è il test χ² di indipendenza dei manuali: è un punteggio che tratta i valori
  delle feature come frequenze. Per `Class`, per esempio, il χ² di indipendenza vale circa 26 mila, il
  punteggio di scikit-learn 11 mila. Va bene per mettere in ordine le feature, non per leggerne il p-value.
""")
code("""
K = 4
top = {nome: sel[col].nlargest(K).index.tolist()
       for nome, col in [('Chi²', 'chi2'), ('Mutual Information', 'mutual_info'), ('T-test', '|t|')]}
for nome, feat in top.items():
    print(f'{nome:<20} {feat}')
comuni = set.intersection(*map(set, top.values()))
print('\\nIn comune a tutti e tre:', sorted(comuni))

fig, ax = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
ordine = sel.sort_values('rank_|t|').index[::-1]
for a, (nome, col) in zip(ax, [('T-test (|t|)', '|t|'), ('Chi²', 'chi2'), ('Mutual Information', 'mutual_info')]):
    valori = sel.loc[ordine, col]
    colori = ['#1f3a93' if f in comuni else ('#5b8def' if valori.rank(ascending=False)[f] <= K else '#cbd2d9')
              for f in ordine]
    a.barh(ordine, valori, color=colori)
    a.set(title=nome, xlabel='Punteggio')
fig.suptitle('Importanza delle feature secondo tre test (blu scuro = top 4 in tutti e tre)',
             fontweight='bold', y=1.0)
plt.tight_layout(); salva(fig, 'feature_selection'); plt.show()

FEATURE_TTEST = top['T-test']
RISULTATI['feature_ttest'] = FEATURE_TTEST
RISULTATI['feature_comuni'] = sorted(comuni)
""")
md("""
**Il T-test da solo non seleziona.** Con più di 100 mila passeggeri quasi ogni differenza, anche
minima, diventa statisticamente significativa: **21 feature su 22 hanno p-value sotto 0,05** (resta
fuori solo la posizione del gate) e molte hanno un p-value così piccolo che il computer lo arrotonda a 0.
Anche con la correzione di Bonferroni non cambia quasi nulla. Su campioni grandi il p-value dice *se* una
differenza esiste, non *quanto* è grande.

Per scegliere 3–4 feature come chiede la strada 2 uso quindi il p-value come filtro e poi ordino per
**|t|**, che a parità di campione cresce con la dimensione della differenza fra i gruppi. Le 4 feature con
il |t| più alto (quindi il p-value più piccolo) sono: **Online boarding, Class, Type of Travel, Inflight
entertainment**.

**I tre test sono d'accordo?** In gran parte sì:

- **imbarco online, classe e tipo di viaggio** sono nelle prime 4 per tutti e tre i test;
- la quarta cambia: il T-test sceglie l'intrattenimento, il Chi² il comfort del sedile, la Mutual
  Information il **wifi**;
- il wifi è il caso più interessante: per il T-test e il Chi² è solo a metà classifica, per la Mutual
  Information è secondo. La sua relazione con la soddisfazione non è lineare (chi dà 5 al wifi è quasi
  sempre soddisfatto, fra 1 e 3 la quota è bassa e quasi uguale, a 4 sale), e la Mutual Information è
  l'unico dei tre test che la vede (§11).

In fondo alle tre classifiche ci sono sempre **genere, posizione del gate, ritardi e comodità
dell'orario**: si possono trascurare senza perdere informazione.
""")

# ---------------------------------------------------------------- 9. Metriche
md("""
## 9. Scelta della metrica

Il task è una classificazione binaria, quindi ogni previsione cade in una delle quattro caselle della
**matrice di confusione** (positivo = soddisfatto):

|  | Previsto soddisfatto | Previsto non soddisfatto |
|---|---|---|
| **Davvero soddisfatto** | Vero positivo (TP) | Falso negativo (FN) |
| **Davvero non soddisfatto** | Falso positivo (FP) | Vero negativo (TN) |

Da qui le metriche:

- **Accuracy** = (TP + TN) / totale. Quota di previsioni corrette. Semplice e leggibile, ma con classi
  sbilanciate può ingannare: qui "sempre insoddisfatto" fa già il 57%.
- **Precision** = TP / (TP + FP). Fra i passeggeri che il modello indica come soddisfatti, quanti lo sono
  davvero. Conta quando il falso positivo costa: per esempio considerare "a posto" un cliente che invece
  sta per andarsene.
- **Recall** (sensibilità) = TP / (TP + FN). Fra i soddisfatti veri, quanti il modello ne trova.
- **Specificity** = TN / (TN + FP). Fra i non soddisfatti veri, quanti il modello ne riconosce. Per la
  compagnia è forse la più utile: sono i passeggeri da recuperare.
- **F1-score** = media armonica di precision e recall, 2·P·R / (P + R). È alta solo se lo sono entrambe;
  utile quando le classi sono sbilanciate.
- **ROC-AUC**: area sotto la curva ROC, che mostra il compromesso fra veri positivi e falsi positivi al
  variare della soglia di decisione. 0,5 = caso, 1 = classificatore perfetto. Non dipende dalla soglia.

**Metrica scelta: accuracy**, come indica il brief. È adatta perché lo sbilanciamento è lieve (57/43) e
i due errori hanno costi simili per la compagnia (per entrambi sbaglio la diagnosi del passeggero).
Per il modello finale riporto comunque anche le altre metriche, per controllare che l'accuracy non
nasconda un errore concentrato su una sola classe. Il riferimento minimo è la **baseline del 57%**.
""")
code("""
baseline = max(y_train.mean(), 1 - y_train.mean())
print(f'Accuracy della baseline (classe più frequente): {baseline:.1%}')
RISULTATI['baseline'] = float(baseline)
""")

# ---------------------------------------------------------------- 10. Modelli
md("""
## 10. Modelli, spot check e ottimizzazione

### 10.1 Modelli candidati

Ne provo sei, molto diversi tra loro, per vedere se una *famiglia* di modelli spicca:

| Modello | Idea | Iperparametri principali (documentazione scikit-learn) |
|---|---|---|
| `LogisticRegression` | modello lineare: combina le feature e le trasforma in probabilità | `C` (inverso della regolarizzazione) |
| `KNeighborsClassifier` | assegna la classe più frequente fra i k passeggeri più simili | `n_neighbors`, `weights` |
| `DecisionTreeClassifier` | una serie di domande sì/no sulle feature | `max_depth`, `min_samples_leaf`, `criterion` |
| `GaussianNB` | Naive Bayes: assume feature indipendenti e distribuite normalmente | (quasi nessuno) |
| `RandomForestClassifier` | **bagging**: tanti alberi su campioni bootstrap e feature casuali, poi voto di maggioranza | `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf` |
| `AdaBoostClassifier` | **boosting**: alberi molto semplici in sequenza, ognuno concentrato sugli errori del precedente | `n_estimators`, `learning_rate` |

Ogni modello è una `Pipeline` con lo `StandardScaler` davanti (§6).

### 10.2 Procedura, uguale per le due strade

1. **Spot check**: ogni modello con gli iperparametri di default, **5-fold cross-validation stratificata**
   sul training set, accuracy media e deviazione standard. Non è un addestramento completo, serve solo a
   vedere quali modelli spiccano.
2. Scelgo i **due migliori** per accuracy media.
3. **Grid search** (`GridSearchCV`) sui due migliori, con la stessa cross-validation.
4. Riaddestro i due modelli ottimizzati su tutto il training set e li **valuto sul test set**.
""")
code("""
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

def pipeline(modello):
    return Pipeline([('scaler', StandardScaler()), ('modello', modello)])

MODELLI = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=SEED),
    'KNN': KNeighborsClassifier(),
    'Decision Tree': DecisionTreeClassifier(random_state=SEED),
    'Naive Bayes': GaussianNB(),
    'Random Forest': RandomForestClassifier(random_state=SEED, n_jobs=-1),
    'AdaBoost': AdaBoostClassifier(random_state=SEED),
}

# Griglie per la grid search: definite per tutti, si usano solo per i due migliori dello spot check
GRIGLIE = {
    'Logistic Regression': {'modello__C': [0.01, 0.1, 1, 10]},
    'KNN': {'modello__n_neighbors': [5, 11, 21, 31], 'modello__weights': ['uniform', 'distance']},
    'Decision Tree': {'modello__max_depth': [8, 12, 16, 20, None], 'modello__min_samples_leaf': [1, 5, 20],
                      'modello__criterion': ['gini', 'entropy']},
    'Naive Bayes': {'modello__var_smoothing': [1e-9, 1e-7, 1e-5]},
    'Random Forest': {'modello__n_estimators': [100, 300], 'modello__max_depth': [None, 20],
                      'modello__max_features': ['sqrt', 0.5], 'modello__min_samples_leaf': [1, 3]},
    'AdaBoost': {'modello__n_estimators': [50, 200, 400], 'modello__learning_rate': [0.1, 0.5, 1.0]},
}

def spot_check(colonne):
    righe = []
    for nome, modello in MODELLI.items():
        t0 = time.time()
        punteggi = cross_val_score(pipeline(modello), X_train[colonne], y_train, cv=cv,
                                   scoring='accuracy', n_jobs=1 if nome == 'Random Forest' else -1)
        righe.append({'modello': nome, 'accuracy_media': punteggi.mean(), 'dev_std': punteggi.std(),
                      'secondi': round(time.time() - t0, 1)})
    return pd.DataFrame(righe).sort_values('accuracy_media', ascending=False).reset_index(drop=True)

def ottimizza(nome, colonne):
    gs = GridSearchCV(pipeline(MODELLI[nome]), GRIGLIE[nome], cv=cv, scoring='accuracy', n_jobs=-1)
    gs.fit(X_train[colonne], y_train)
    return gs

def valuta(modello, colonne):
    pred = modello.predict(X_test[colonne])
    prob = modello.predict_proba(X_test[colonne])[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {'accuracy': accuracy_score(y_test, pred), 'precision': precision_score(y_test, pred),
            'recall': recall_score(y_test, pred), 'specificity': tn / (tn + fp),
            'f1': f1_score(y_test, pred), 'roc_auc': roc_auc_score(y_test, prob)}

def grafico_spot(tab, titolo, nome_file):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    t = tab.iloc[::-1]
    colori = ['#1f3a93' if i < 2 else '#9aa5b1' for i in t.index]
    ax.barh(t['modello'], t['accuracy_media'], xerr=t['dev_std'], color=colori)
    for i, v in enumerate(t['accuracy_media']):
        ax.text(v + 0.003, i, f'{v:.3f}', va='center', fontsize=9)
    ax.axvline(baseline, color='#d1495b', ls='--', lw=1)
    ax.text(baseline + 0.003, -0.6, 'baseline', color='#d1495b', fontsize=8)
    ax.set(title=titolo, xlabel='Accuracy media in 5-fold CV (blu = i due migliori)', xlim=(0.5, 1.0))
    plt.tight_layout(); salva(fig, nome_file); plt.show()
""")

# ---------------------------------------------------------------- 10.3 Strada 1
md("### 10.3 Strada 1 — tutte le feature")
code("""
FEATURE_TUTTE = X_train.columns.tolist()
spot1 = spot_check(FEATURE_TUTTE)
grafico_spot(spot1, f'Strada 1 · spot check con tutte le {len(FEATURE_TUTTE)} feature', 'spot_strada1')
spot1.round(4)
""")
code("""
migliori1 = spot1['modello'].head(2).tolist()
print('I due migliori:', migliori1)
grid1 = {}
for nome in migliori1:
    t0 = time.time()
    grid1[nome] = ottimizza(nome, FEATURE_TUTTE)
    print(f'{nome}: {grid1[nome].best_score_:.4f} in CV con {grid1[nome].best_params_}'
          f' ({time.time() - t0:.0f} s, {len(grid1[nome].cv_results_["params"])} combinazioni)')
""")
code("""
test1 = pd.DataFrame({nome: valuta(gs.best_estimator_, FEATURE_TUTTE) for nome, gs in grid1.items()}).T
test1.insert(0, 'accuracy CV', [grid1[n].best_score_ for n in test1.index])
test1.round(4)
""")

# ---------------------------------------------------------------- 10.4 Strada 2
md(f"""
### 10.4 Strada 2 — solo le 4 feature più rilevanti nel T-test

Uso le quattro feature con il p-value più basso nel T-test (§8): imbarco online, classe, tipo di viaggio e
intrattenimento. Stessa procedura, stesso seme, stesse griglie.
""")
code("""
print('Feature della strada 2:', FEATURE_TTEST)
spot2 = spot_check(FEATURE_TTEST)
grafico_spot(spot2, 'Strada 2 · spot check con le 4 feature del T-test', 'spot_strada2')
spot2.round(4)
""")
code("""
migliori2 = spot2['modello'].head(2).tolist()
print('I due migliori:', migliori2)
grid2 = {}
for nome in migliori2:
    t0 = time.time()
    grid2[nome] = ottimizza(nome, FEATURE_TTEST)
    print(f'{nome}: {grid2[nome].best_score_:.4f} in CV con {grid2[nome].best_params_}'
          f' ({time.time() - t0:.0f} s, {len(grid2[nome].cv_results_["params"])} combinazioni)')
""")
code("""
test2 = pd.DataFrame({nome: valuta(gs.best_estimator_, FEATURE_TTEST) for nome, gs in grid2.items()}).T
test2.insert(0, 'accuracy CV', [grid2[n].best_score_ for n in test2.index])
test2.round(4)
""")
code("""
# Quante combinazioni diverse di valori esistono con 4 feature? Spiega il "tetto" della strada 2
combinazioni = X_train[FEATURE_TTEST].drop_duplicates().shape[0]
gruppi = X_train[FEATURE_TTEST].assign(y=y_train).groupby(FEATURE_TTEST)['y'].agg(['mean', 'size'])
tetto = (gruppi['size'] * np.maximum(gruppi['mean'], 1 - gruppi['mean'])).sum() / len(X_train)
print(f'Combinazioni distinte delle 4 feature nel train: {combinazioni}')
print(f'Accuracy massima possibile sul train con queste 4 feature: {tetto:.4f}')
RISULTATI['tetto_strada2'] = float(tetto)
""")
md("""
Con 4 feature discrete (6 livelli di imbarco online × 3 classi × 2 tipi di viaggio × 6 livelli di
intrattenimento) esistono al massimo poche centinaia di profili di passeggero diversi. Passeggeri con lo
stesso profilo ma esito diverso non si possono distinguere: per questo nella strada 2 tutti i modelli
flessibili si fermano sullo stesso valore, e anche il modello perfetto non potrebbe superare il tetto
calcolato sopra. Il limite non è il modello, è l'informazione disponibile.
""")

# ---------------------------------------------------------------- 11. Confronto
md("## 11. Confronto tra le due strade")
code("""
confronto = pd.concat([test1.assign(strada='1 · tutte le feature'),
                       test2.assign(strada='2 · 4 feature T-test')]).reset_index(names='modello')
confronto = confronto[['strada', 'modello', 'accuracy CV', 'accuracy', 'precision', 'recall',
                       'specificity', 'f1', 'roc_auc']]
confronto.round(4)
""")
code("""
fig, ax = plt.subplots(figsize=(10, 4))
etichette = [f"{r.strada.split(' ·')[0]} · {r.modello}" for r in confronto.itertuples()]
colori = ['#1f3a93' if s.startswith('1') else '#5b8def' for s in confronto['strada']]
ax.barh(etichette[::-1], confronto['accuracy'][::-1], color=colori[::-1])
for i, v in enumerate(confronto['accuracy'][::-1]):
    ax.text(v + 0.003, i, f'{v:.2%}', va='center', fontsize=10)
ax.axvline(baseline, color='#d1495b', ls='--', lw=1)
ax.set(title='Accuracy sul test set: strada 1 (tutte le feature) contro strada 2 (4 feature)',
       xlabel='Accuracy sul test set', xlim=(0.5, 1.0))
plt.tight_layout(); salva(fig, 'confronto_strade'); plt.show()

# Il modello finale si sceglie sull'accuracy in cross-validation, non sul test: scegliere guardando il
# test lo trasformerebbe in un secondo validation set e renderebbe ottimista la stima finale
migliore = confronto.sort_values('accuracy CV', ascending=False).iloc[0]
print(f'Miglior modello in CV: {migliore.modello} ({migliore.strada}) — accuracy test {migliore.accuracy:.4f}')
print('È anche il migliore sul test:', migliore.accuracy == confronto['accuracy'].max())
""")
code("""
# Quanto è precisa l'accuracy sul test? Intervallo di Wilson al 95%
corretti = {}
for r in confronto.itertuples():
    grid = grid1 if r.strada.startswith('1') else grid2
    col = FEATURE_TUTTE if r.strada.startswith('1') else FEATURE_TTEST
    corretti[f'{r.strada.split(" ·")[0]} · {r.modello}'] = grid[r.modello].best_estimator_.predict(X_test[col]) == y_test.values
for nome, ok in corretti.items():
    ic = confidence_interval_proportion(int(ok.sum()), len(ok))
    print(f'{nome:<20} accuracy {ic.estimate:.4f}  IC 95% [{ic.lower:.4f}, {ic.upper:.4f}]')

# Le differenze fra modelli sono reali? Test di McNemar: i modelli sono valutati sugli STESSI passeggeri,
# quindi il confronto è appaiato e conta solo chi uno indovina e l'altro sbaglia
def mcnemar(a, b):
    solo_a, solo_b = int((a & ~b).sum()), int((~a & b).sum())
    return solo_a, solo_b, stats.binomtest(solo_a, solo_a + solo_b).pvalue if solo_a + solo_b else 1.0

for x, z in [('1 · Random Forest', '1 · Decision Tree'), ('1 · Random Forest', '2 · Random Forest'),
             ('2 · Random Forest', '2 · Decision Tree')]:
    sa, sb, p = mcnemar(corretti[x], corretti[z])
    print(f'McNemar {x} vs {z}: indovina solo il primo {sa}, solo il secondo {sb}, p = {p:.2g}')

# Il modello finale: confusione e curva ROC sul test set
NOME_FINALE = migliore.modello
GRID_FINALE = (grid1 if migliore.strada.startswith('1') else grid2)[NOME_FINALE]
COLONNE_FINALI = FEATURE_TUTTE if migliore.strada.startswith('1') else FEATURE_TTEST
finale = GRID_FINALE.best_estimator_
pred = finale.predict(X_test[COLONNE_FINALI])

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=['Non sodd.', 'Sodd.'],
                                        cmap='Blues', values_format=',', ax=ax[0], colorbar=False)
ax[0].set(title=f'Matrice di confusione · {NOME_FINALE}, test set', xlabel='Classe prevista',
          ylabel='Classe reale')
ax[0].grid(False)
for nome, gs, col, colore in [(f'Strada 1 · {NOME_FINALE}', grid1.get(NOME_FINALE), FEATURE_TUTTE, '#1f3a93'),
                              (f'Strada 2 · {migliori2[0]}', grid2[migliori2[0]], FEATURE_TTEST, '#5b8def')]:
    if gs is not None:
        prob = gs.best_estimator_.predict_proba(X_test[col])[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax[1].plot(fpr, tpr, color=colore, lw=2, label=f'{nome} (AUC = {roc_auc_score(y_test, prob):.3f})')
ax[1].plot([0, 1], [0, 1], ls='--', color='grey', lw=1)
ax[1].set(title='Curva ROC sul test set', xlabel='Tasso di falsi positivi', ylabel='Tasso di veri positivi')
ax[1].legend(loc='lower right')
plt.tight_layout(); salva(fig, 'finale_confusione_roc'); plt.show()
print(classification_report(y_test, pred, target_names=['Non soddisfatto', 'Soddisfatto'], digits=3))
""")
code("""
# Quali feature usa il modello finale? Permutation importance sul test set: quanto cala l'accuracy
# se mescolo a caso i valori di una feature (più robusta dell'importanza interna della Random Forest)
imp = permutation_importance(finale, X_test[COLONNE_FINALI], y_test, scoring='accuracy',
                             n_repeats=5, random_state=SEED, n_jobs=-1)
importanza = pd.Series(imp.importances_mean, index=COLONNE_FINALI).sort_values()

fig, ax = plt.subplots(figsize=(9, 6))
colori = ['#1f3a93' if f in VOTI else '#d4a017' for f in importanza.index]
ax.barh(importanza.index, importanza.values, color=colori)
ax.set(title=f'Cosa guida la previsione · permutation importance ({NOME_FINALE})',
       xlabel='Calo di accuracy se la feature viene mescolata')
ax.legend(handles=[plt.matplotlib.patches.Patch(color='#1f3a93', label='Servizio (leva della compagnia)'),
                   plt.matplotlib.patches.Patch(color='#d4a017', label='Profilo / viaggio')],
          loc='lower right')
plt.tight_layout(); salva(fig, 'importanza'); plt.show()
imp_interna = pd.Series(finale.named_steps['modello'].feature_importances_, index=COLONNE_FINALI)
classifiche = pd.DataFrame({'permutation': importanza.rank(ascending=False).astype(int),
                            'impurity (interna RF)': imp_interna.rank(ascending=False).astype(int)})
classifiche.sort_values('permutation').head(8)
""")
md("""
**Due misure di importanza, un nucleo stabile.** La permutation importance misura quanto cala l'accuracy
se una feature viene mescolata; l'importanza interna della Random Forest misura quanto ogni feature
riduce l'impurità negli alberi. Non danno lo stesso ordine: per la prima vince il tipo di viaggio, per la
seconda l'imbarco online. Il motivo è la correlazione fra feature: se mescolo l'imbarco online, una parte
della sua informazione resta nella classe, nel tipo di viaggio e nella prenotazione online, e il calo di
accuracy sottostima il suo peso.

Il risultato che regge con entrambe le misure è il **nucleo di quattro feature: imbarco online, wifi, tipo
di viaggio e classe o tipo di cliente**.
""")
code("""
# Il wifi, da vicino: la relazione non lineare vista dalla Mutual Information
wifi = train.groupby('Inflight wifi service')[TARGET].agg(['mean', 'size'])
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(wifi.index.astype(str), wifi['mean'], color=['#cbd2d9'] + ['#5b8def'] * 4 + ['#1f3a93'])
for i, (m, n) in enumerate(zip(wifi['mean'], wifi['size'])):
    ax.text(i, m + 0.02, f'{m:.0%}', ha='center', fontsize=9)
ax.set(title='Quota di soddisfatti per voto al wifi di bordo', xlabel='Voto al wifi (0 = non valutato)',
       ylabel='Quota di soddisfatti', ylim=(0, 1.1))
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
plt.tight_layout(); salva(fig, 'wifi'); plt.show()
zero = train[train['Inflight wifi service'] == 0]
print('Wifi = 0:', len(zero), 'passeggeri ·',
      'in Business', f"{(zero['Class'] == 'Business').mean():.0%}", '· per lavoro',
      f"{(zero['Type of Travel'] == 'Business travel').mean():.0%}")
wifi.round(3)
""")

# ---------------------------------------------------------------- 12. Salvataggio
code("""
RISULTATI.update({
    'spot1': spot1.round(4).to_dict('records'), 'spot2': spot2.round(4).to_dict('records'),
    'grid1': {n: {'cv': round(g.best_score_, 4), 'params': {k.replace('modello__', ''): v
              for k, v in g.best_params_.items()}} for n, g in grid1.items()},
    'grid2': {n: {'cv': round(g.best_score_, 4), 'params': {k.replace('modello__', ''): v
              for k, v in g.best_params_.items()}} for n, g in grid2.items()},
    'confronto': confronto.round(4).to_dict('records'),
    'finale': {'modello': NOME_FINALE, 'strada': migliore.strada},
    'confusione': confusion_matrix(y_test, pred).tolist(),
    'importanza_top': importanza.sort_values(ascending=False).round(4).head(8).to_dict(),
    'wifi_soddisfatti': wifi['mean'].round(3).to_dict(),
})
(OUT / 'risultati.json').write_text(json.dumps(RISULTATI, indent=2, default=str), encoding='utf-8')
print('salvato', OUT / 'risultati.json')
""")

# ---------------------------------------------------------------- 13. Conclusioni
md("""
## 12. Valutazione finale e discussione

**Il modello migliore è la Random Forest della strada 1, con tutte le feature: accuracy del 96,4% sul
test set**, contro il 56,6% della baseline. Gli iperparametri scelti dalla grid search sono 300 alberi,
profondità massima 20 e metà delle feature valutate a ogni divisione (`max_features = 0.5`). Il risultato
sul test (96,35%) coincide con quello in cross-validation (96,44%): il modello non è in overfitting sul
training set. Anche le altre metriche sono alte e bilanciate (precision 97,4%, recall 94,1%, F1 95,7%,
ROC-AUC 0,995): l'accuracy non nasconde un errore concentrato su una classe. Con 25.976 passeggeri di test
l'intervallo di confidenza al 95% dell'accuracy è stretto (circa ±0,2 punti), e il test di McNemar
conferma che la Random Forest è meglio del Decision Tree anche se la differenza è di un solo punto. Il modello riconosce
soprattutto i non soddisfatti (specificity 98,1%), che sono i passeggeri da recuperare: su 25.976
passeggeri del test sbaglia 280 falsi soddisfatti e 668 falsi insoddisfatti.

**Strada 1 contro strada 2.**

| | Strada 1 · tutte le feature | Strada 2 · 4 feature dal T-test |
|---|---|---|
| Accuracy sul test | 96,4% (Random Forest) | 86,7% (Random Forest = Decision Tree) |
| Modelli migliori | Random Forest, Decision Tree | Random Forest, Decision Tree: previsioni identiche |
| Pregio | prevede meglio | semplice da spiegare e da raccogliere: bastano 4 domande |
| Limite | serve l'intero questionario | tetto di accuracy fissato dall'informazione: pochi profili distinti |

La strada 2 perde quasi 10 punti di accuracy: un errore ogni 8 passeggeri invece di uno ogni 27. Nella
strada 2 Random Forest e Decision Tree fanno le stesse identiche previsioni (il test di McNemar non trova
nemmeno un passeggero su cui differiscono): entrambi hanno raggiunto il
tetto dell'87% fissato dalle 4 feature, e oltre non si può andare. Le 4
feature del T-test catturano la parte più grossa del fenomeno, ma i servizi esclusi (wifi, comfort del
sedile, pulizia, servizio a bordo) aggiungono informazione che le prime quattro non contengono. Il
T-test, che guarda una feature alla volta e solo alla differenza delle medie, non può vederlo. **Per
prevedere scelgo la strada 1.** La strada 2 resta utile come sintesi per il management: con quattro
informazioni si indovina già nell'87% dei casi.

**Cosa dice il modello alla compagnia.**

Per la Random Forest le feature che pesano di più, con entrambe le misure di importanza, sono **imbarco
online, wifi di bordo, tipo di viaggio** e, a seconda della misura, classe o tipo di cliente. Tipo di
viaggio, classe e cliente descrivono *chi* è il passeggero; imbarco online e wifi sono servizi che la
compagnia controlla direttamente.

1. **Il wifi è la prima leva.** Ha un effetto a soglia: con voto 1–3 è soddisfatto un passeggero su
   quattro, con 4 il 60%, con 5 il 99%. Conviene puntare a un servizio eccellente: un miglioramento
   parziale (da 2 a 3) non sposta nulla.
2. **Il digitale in generale**: imbarco online e prenotazione online sono, con il wifi, i servizi dove la
   distanza fra soddisfatti e non è più netta. Sono anche leve a basso impatto ambientale: migliorano
   l'esperienza senza aggiungere peso o consumi al volo.
3. **Il problema è il viaggio per motivi personali**, insoddisfatto in ogni classe, Business compresa
   (circa 1 su 10 soddisfatto). È un quarto dei passeggeri solo in Eco: il segmento dove ogni
   miglioramento rende di più. Il prodotto oggi sembra disegnato per chi viaggia per lavoro.
4. **Fidelizzazione**: i clienti non fedeli sono soddisfatti la metà delle volte rispetto ai fedeli.
5. **Ritardi, posizione del gate e orario contano poco** per la soddisfazione dichiarata.

**Limiti.**

- I voti ai servizi vengono dallo **stesso questionario** del giudizio finale: chi è soddisfatto tende a
  dare voti alti a tutto. Parte dell'accuratezza viene da questa coerenza interna, e il modello è utile
  per capire *cosa pesa* più che per prevedere la soddisfazione **prima** del volo, quando i voti non ci
  sono ancora.
- Le relazioni trovate sono **associazioni**, non effetti causali: che migliorare il wifi aumenti la
  soddisfazione è un'ipotesi da verificare con un test (per esempio wifi gratuito su alcune rotte).
- "Neutrale" e "insoddisfatto" sono uniti nella stessa classe: non si possono distinguere i passeggeri
  delusi da quelli indifferenti.
- Un dettaglio sospetto: il 3% di passeggeri con wifi "non valutato" (voto 0) è soddisfatto quasi al
  100%. Sono in maggioranza viaggiatori d'affari in Business (63% in Business, 79% per lavoro), ma
  questo spiega al massimo un 72% di soddisfatti, non il 99,7%. Potrebbe essere un artefatto di come è
  stato costruito il dataset, e il modello lo sfrutta.
- Le 4 feature della strada 2 sono state scelte su tutto il training set, poi usato anche per la
  cross-validation della strada 2: quella stima in CV è leggermente ottimista. La stima sul test, che
  non ha partecipato alla scelta, non ne risente.
- Lo studio è **osservazionale** (un questionario, non un esperimento) e non so come sono stati
  selezionati i passeggeri: i p-value e gli intervalli presuppongono un campione casuale, quindi vanno
  letti come misure di precisione indicative.
- Il dataset non contiene rotte, date, prezzo del biglietto né compagnia concorrente: variabili che
  probabilmente spiegherebbero una parte dell'errore residuo.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "Progetto_Finale_DS.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("scritto", out)
