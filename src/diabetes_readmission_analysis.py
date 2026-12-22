"""Predicting early hospital readmission (<30 days) in diabetic patients.

Script export of notebooks/diabetes_code_readmission_analysis.ipynb (the notebook is the main,
maintained version and includes the outputs). Run from the src/ folder:  python diabetes_readmission_analysis.py
Requires data/diabetic_data.csv (see data/README.md). Figures are shown with plt.show() and saved in ../results/.
"""

# %%
# %matplotlib inline
import pandas
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix
import numpy as np

pandas.set_option('display.max_columns', None)
pandas.set_option('display.expand_frame_repr', False)
#pandas.set_option('max_colwidth', -1)
pandas.set_option('display.precision', 3)

# %% [markdown]
# ## 1. Read the data & Exploratory Data Analysis (EDA)

# %%

# Lectura de dades (saltant la fila corrupta 16556 i evitant el DtypeWarning amb low_memory=False)
data_raw = pandas.read_csv('../data/diabetic_data.csv', na_values="?", on_bad_lines='skip', low_memory=False)

print("Dimensions originals del dataset (files, columnes):", data_raw.shape)
print("\nPrimeres 5 files:")
print(data_raw.head(5))

# Descripció univariant general de totes les variables
print("\nDescripció general de les dades originals:")
print(data_raw.describe(include='all'))

# Comprovació de valors nuls (missing values) i percentatge per columna
print("\nPercentatge de valors nuls per columna:")
null_pct = data_raw.isnull().mean() * 100
print(null_pct[null_pct > 0].sort_values(ascending=False))

# Distribució de la variable objectiu original (readmitted)
print("\nDistribució original de la variable objectiu (readmitted):")
print(data_raw['readmitted'].value_counts())
print("\nPercentatges de la variable objectiu:")
print(data_raw['readmitted'].value_counts(normalize=True) * 100)

data_raw['readmitted'].value_counts().plot(kind='bar', title='Distribució original de readmitted')
plt.ylabel('Nombre de registres')
plt.show()

# %%
# Selecció de les variables pròpiament numèriques (excloent els IDs nominals)
num_cols_reals = [
    'time_in_hospital', 'num_lab_procedures', 'num_procedures',
    'num_medications', 'number_outpatient', 'number_emergency',
    'number_inpatient', 'number_diagnoses'
]

# Histogrames de les variables numèriques
data_raw[num_cols_reals].hist(bins=15, figsize=(14, 10))
plt.suptitle("Histogrames de les variables numèriques originals")
plt.tight_layout()
plt.show()

# Boxplots per detectar distribucions i valors atípics
plt.figure(figsize=(14, 6))
data_raw.boxplot(column=num_cols_reals, meanline=False, showmeans=True)
plt.xticks(rotation=45)
plt.title("Boxplots de les variables numèriques originals")
plt.tight_layout()
plt.show()

# Identificació d'outliers univariants (> mitjana + 2*std)
print("Nombre de possibles outliers (> mean + 2*std) per variable numèrica:")
for col in num_cols_reals:
    n_out = (data_raw[col] > data_raw[col].mean() + 2 * data_raw[col].std()).sum()
    print(f"  - {col}: {n_out} registres ({n_out/len(data_raw)*100:.2f}%)")

# Anàlisi univariant segons l'etiqueta (readmitted)
print("\nMitjanes de variables numèriques agrupades per readmitted:")
print(data_raw.groupby('readmitted')[num_cols_reals].mean())

# Anàlisi bivariant: matriu de correlació de Pearson entre variables numèriques
print("\nMatriu de correlació de Pearson:")
print(data_raw[num_cols_reals].corr(method='pearson'))

# %% [markdown]
# ## 2. Preparació, Neteja i Transformació de les Dades

# %%
# 2.1. Filtratge de la Mostra (Criteris d'Inclusió i Exclusió)

data = data_raw.copy()

# Eliminar columna identificador (si existeix encounter_id)
data = data.drop(labels='encounter_id', axis=1, errors='ignore')

# 1. Filtrar estades hospitalàries d'entre 1 i 14 dies
data = data[(data['time_in_hospital'] >= 1) & (data['time_in_hospital'] <= 14)]

# 2. Eliminar pacients morts o traslladats a hospici
data = data[~data['discharge_disposition_id'].isin([11, 13, 14, 19, 20, 21])]

# 3. Mantenir només la primera visita de cada pacient
data = data.drop_duplicates(subset=['patient_nbr'], keep='first')

# 4. Eliminar columna identificador (si existeix patient_nbr)
data = data.drop(labels='patient_nbr', axis=1, errors='ignore')

# 5. Eliminar registres amb gènere invàlid ('Unknown/Invalid')
data = data[data['gender'] != 'Unknown/Invalid']

print("Dimensions després del filtratge (2.1):", data.shape)
print(data[0:10])

# %%
# 2.2. Tractament de Valors Nuls (Missing Values)

# 1. Eliminar la columna de pes (weight) i el codi de pagador (payer_code)
data = data.drop(labels=['weight', 'payer_code'], axis=1, errors='ignore')

# 2. Agrupar els valors buits de medical_specialty en la categoria "missing"
data['medical_specialty'] = data['medical_specialty'].fillna('missing') # La falta de especialitat en si podria aportar informació. Si el descartem, perderem la meitat de les dades.

# 3. Preservar explícitament 'None' a max_glu_serum i A1Cresult
for col_test in ['max_glu_serum', 'A1Cresult']:
    if col_test in data.columns:
        data[col_test] = data[col_test].fillna('None')

# 4. Eliminar columnes constants (variància zero, p. ex. examide, citoglipton)
# (Basat en Feature Selection per variància de Preprocessing2 (1))
cols_constants = [c for c in data.columns if data[c].nunique(dropna=False) <= 1]
print("Columnes constants eliminades (variància 0):", cols_constants)
data = data.drop(columns=cols_constants)

print(data[0:10])

# %%
# 2.3. Simplificació i Transformació de Variables

# 1. Agrupar l'edat en intervals grans (<30, 30-60, >60)
age_map = {
    '[0-10)': '<30', '[10-20)': '<30', '[20-30)': '<30',
    '[30-40)': '30-60', '[40-50)': '30-60', '[50-60)': '30-60',
    '[60-70)': '>60', '[70-80)': '>60', '[80-90)': '>60', '[90-100)': '>60'
}
data['age'] = data['age'].replace(age_map)


# 2. Simplificar els diagnòstics (diag_1, diag_2 i diag_3) en grans categories ICD-9. Hi havia masses familias médicas
def agrupar_diagnostic(codi):
    if pandas.isna(codi):
        return 'Other'
    codi_str = str(codi).strip()
    if codi_str.startswith(('V', 'E')):
        return 'Other'

    try:
        num = int(np.floor(float(codi_str)))
    except ValueError:
        return 'Other'

    if 390 <= num <= 459 or num == 785:
        return 'Circulatory'
    elif 460 <= num <= 519 or num == 786:
        return 'Respiratory'
    elif 520 <= num <= 579 or num == 787:
        return 'Digestive'
    elif num == 250:
        return 'Diabetes'
    elif 800 <= num <= 999:
        return 'Injury'
    elif 710 <= num <= 739:
        return 'Musculoskeletal'
    elif (580 <= num <= 629) or num == 788:
        return 'Genitourinary'
    elif 140 <= num <= 239:
        return 'Neoplasms'
    else:
        return 'Other'

for col_diag in ['diag_1', 'diag_2', 'diag_3']:
    data[col_diag] = data[col_diag].apply(agrupar_diagnostic)
    # Agrupar a 'Other' les categories que representin menys del 3.5% dels casos
    freq = data[col_diag].value_counts(normalize=True)
    categories_minoritaries = freq[freq < 0.035].index
    data[col_diag] = data[col_diag].replace(categories_minoritaries, 'Other')


# 3. Convertir i simplificar els IDs nominals (evitant que es tractin com a numèrics)
# discharge_disposition_id: 1 = Home, resta = Other
data['discharge_disposition_id'] = np.where(data['discharge_disposition_id'] == 1, 'Home', 'Other')

# admission_source_id: 7 = Emergency, 1/2/3 = Referral, resta = Other
def agrupar_admission_source(val):
    if val == 7:
        return 'Emergency'
    elif val in [1, 2, 3]:
        return 'Referral'
    else:
        return 'Other'

data['admission_source_id'] = data['admission_source_id'].apply(agrupar_admission_source)

# admission_type_id i medical_specialty: agrupar categories minoritàries (< 3.5%) en 'Other'
data['admission_type_id'] = data['admission_type_id'].astype(str)
freq_adm = data['admission_type_id'].value_counts(normalize=True)
data['admission_type_id'] = data['admission_type_id'].replace(freq_adm[freq_adm < 0.035].index, 'Other')

freq_spec = data['medical_specialty'].value_counts(normalize=True)
data['medical_specialty'] = data['medical_specialty'].replace(freq_spec[freq_spec < 0.035].index, 'Other')

print(data[['age', 'diag_1', 'diag_2', 'diag_3', 'discharge_disposition_id', 'medical_specialty']][0:10])

# %%
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 2.4. Adequació Final per al Modelatge Predictiu

# 1. Definir i binaritzar la variable objectiu (readmitted):
# 1 = reingrés en menys de 30 dies ('<30'), 0 = no reingrés o >30 dies ('NO', '>30')
data['readmitted'] = (data['readmitted'] == '<30').astype(int)

print("Distribució final de la variable objectiu binària (0 vs 1):")
print(data['readmitted'].value_counts())
print(data['readmitted'].value_counts(normalize=True) * 100)

# 2. Tractament dels valors nuls residuals (imputem 'Unknown' a les categòriques buides)
for col in data.select_dtypes(include=['object']).columns:
    data[col] = data[col].fillna('Unknown')

# Si quedés algun nul en columnes numèriques, s'elimina la fila
data = data.dropna()

# 3. Separar les característiques (X) de la variable objectiu (y)
X = data.drop(labels='readmitted', axis=1)
y = data['readmitted']

# 4. Codificació de variables categòriques (One-Hot Encoding)
X = pandas.get_dummies(X, drop_first=True)
feature_names = X.columns.tolist()

# 5. Divisió de les dades en Train (80%) i Test (20%) estratificada
X_train_df, X_test_df, y_train_s, y_test_s = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Guardem una còpia sense escalar per comprovar l'impacte de la normalització (PCA i K-NN)
X_train_raw_np = X_train_df.astype(float).to_numpy()
X_test_raw_np = X_test_df.astype(float).to_numpy()

# 6. Escalat de les variables numèriques reals (només ajustat sobre Train per evitar data leakage)
scaler = StandardScaler()
cols_numeriques = [c for c in num_cols_reals if c in X_train_df.columns]

X_train_scaled_df = X_train_df.copy()
X_test_scaled_df = X_test_df.copy()

X_train_scaled_df[cols_numeriques] = scaler.fit_transform(X_train_df[cols_numeriques])
X_test_scaled_df[cols_numeriques] = scaler.transform(X_test_df[cols_numeriques])

# Convertim a matrius NumPy (float)
X_train = X_train_scaled_df.astype(float).to_numpy()
X_test = X_test_scaled_df.astype(float).to_numpy()
y_train = y_train_s.to_numpy().astype(int)
y_test = y_test_s.to_numpy().astype(int)

print("\nMida Train:", X_train.shape, "Mida Test:", X_test.shape)

data.to_csv('../results/diabetic_data_preprocessed.csv', index=False)

# %% [markdown]
# ## 3. Visualització i Reducció de Dimensionalitat: PCA i LDA

# %%
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# 3.1. Importància de la normalització abans de fer PCA (sobre Train)
pca_raw = PCA(n_components=2).fit(X_train_raw_np)
X_pca_raw = pca_raw.transform(X_train_raw_np)

pca_std = PCA(n_components=2).fit(X_train)
X_pca_std = pca_std.transform(X_train)

fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))
for l, c, m, lbl in zip([0, 1], ['blue', 'red'], ['o', '^'], ['No reingrés / >30 (0)', 'Reingrés <30 (1)']):
    ax1.scatter(X_pca_raw[y_train == l, 0], X_pca_raw[y_train == l, 1], color=c, label=lbl, alpha=0.2, marker=m)
    ax2.scatter(X_pca_std[y_train == l, 0], X_pca_std[y_train == l, 1], color=c, label=lbl, alpha=0.2, marker=m)

ax1.set_title('PCA (2D) SENSE estandarditzar')
ax2.set_title('PCA (2D) AMB estandardització')
for ax in (ax1, ax2):
    ax.set_xlabel('1r component principal')
    ax.set_ylabel('2n component principal')
    ax.legend(loc='upper right')
    ax.grid(True)
plt.tight_layout()
plt.show()

# 3.2. Variància explicada acumulada segons el nombre de components principals
pca_full = PCA().fit(X_train)
totVarExp = np.cumsum(np.round(pca_full.explained_variance_ratio_, decimals=4) * 100)

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(totVarExp) + 1), totVarExp)
plt.xlabel('Nombre de components principals')
plt.ylabel('% Variància explicada acumulada')
plt.title('Components Principals vs Variància Explicada Total')
plt.grid(True)
plt.tight_layout()
plt.show()

# 3.3. Proves de separabilitat amb LDA (1 component, ja que tenim 2 classes)
lda_vis = LinearDiscriminantAnalysis(n_components=1)
X_lda_train = lda_vis.fit_transform(X_train, y_train)

plt.figure(figsize=(8, 4))
plt.hist(X_lda_train[y_train == 0], bins=30, alpha=0.5, density=True, label='Classe 0 (No / >30)')
plt.hist(X_lda_train[y_train == 1], bins=30, alpha=0.5, density=True, label='Classe 1 (<30)')
plt.xlabel('LDA 1')
plt.ylabel('Densitat')
plt.title('Distribució de les classes projectades amb LDA')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Model 1: Naïve Bayes

# %%
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score

# Definim 5-fold Stratified Cross-Validation (unificat per a tots els models)
n_cv = 5
cv5 = StratifiedKFold(n_splits=n_cv, shuffle=True, random_state=42)

# 4.1. Avaluació inicial per Cross-Validation sobre Train (llindar per defecte = 0.5)
gnb = GaussianNB()
cv_scores_nb_acc = cross_val_score(gnb, X=X_train, y=y_train, cv=cv5, scoring='accuracy')
cv_scores_nb_f1 = cross_val_score(gnb, X=X_train, y=y_train, cv=cv5, scoring='f1')

print("--- NAÏVE BAYES (5-fold CV sobre Train, llindar per defecte 0.5) ---")
print(f"Accuracy mitjana CV: {np.mean(cv_scores_nb_acc):.4f} (+/- {np.std(cv_scores_nb_acc):.4f})")
cv_acc_nb_def = float(np.mean(cv_scores_nb_acc))
cv_f1_nb_def = float(np.mean(cv_scores_nb_f1))
print(f"F1-score (classe 1) mitjana CV: {cv_f1_nb_def:.4f} (+/- {np.std(cv_scores_nb_f1):.4f})")

pred_cv_nb = cross_val_predict(GaussianNB(), X=X_train, y=y_train, cv=cv5)
print("\nMatriu de confusió (CV Train):")
print(confusion_matrix(y_train, pred_cv_nb))
print("\nInforme de classificació (CV Train):")
print(classification_report(y_train, pred_cv_nb))

# %%
# 4.2. Ajust del llindar de probabilitat (Threshold Tuning) per maximitzar F1 de la classe 1
def filterp(th, ProbClass1):
    """Donat un llindar 'th' i probabilitats de la classe 1, retorna les prediccions binàries."""
    return (ProbClass1 > th).astype(int)

clf_nb = GaussianNB()
lth = []
f1_cv_opt_list = []

candidate_thresholds = np.linspace(0.01, 0.99, 99)

for train_index, val_index in cv5.split(X_train, y_train):
    X_tr_fold, X_val_fold = X_train[train_index], X_train[val_index]
    y_tr_fold, y_val_fold = y_train[train_index], y_train[val_index]

    clf_nb.fit(X_tr_fold, y_tr_fold)
    probs = clf_nb.predict_proba(X_val_fold)
    ProbClass1 = probs[:, 1]

    res = np.array([[th, f1_score(y_val_fold, filterp(th, ProbClass1), pos_label=1, zero_division=0)]
                    for th in candidate_thresholds])

    pl = np.argmax(res[:, 1])
    lth.append(res[pl, 0])
    f1_cv_opt_list.append(res[pl, 1])

thdef = np.mean(lth)
print(f"Llindar òptim seleccionat en 5-fold CV: {thdef:.4f}")
print(f"F1-score mitjà esperat en CV amb llindar òptim: {np.mean(f1_cv_opt_list):.4f}")

# 4.3. Avaluació final de Naïve Bayes sobre el conjunt de VALIDACIÓ (X_test, y_test)
gnb_final = GaussianNB()
gnb_final.fit(X_train, y_train)

# Predicció amb llindar estàndard (0.5)
pred_nb_default = gnb_final.predict(X_test)
print("\n--- RESULTATS NAÏVE BAYES A VALIDACIÓ (Llindar 0.5) ---")
print(confusion_matrix(y_test, pred_nb_default))
print(f"Accuracy: {accuracy_score(y_test, pred_nb_default):.4f}")
print(classification_report(y_test, pred_nb_default))

# Predicció amb llindar ajustat (thdef)
probs_test_nb = gnb_final.predict_proba(X_test)
pred_nb_opt = filterp(thdef, probs_test_nb[:, 1])
print(f"\n--- RESULTATS NAÏVE BAYES A VALIDACIÓ (Llindar ajustat = {thdef:.4f}) ---")
print(confusion_matrix(y_test, pred_nb_opt))
print(f"Accuracy: {accuracy_score(y_test, pred_nb_opt):.4f}")
print(classification_report(y_test, pred_nb_opt))

# %%
# 4.4. Millora de Naïve Bayes: suavitzat de variància (GaussianNB) i BernoulliNB
from sklearn.naive_bayes import BernoulliNB
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer

f1_scorer = make_scorer(f1_score, pos_label=1, zero_division=0)

# A) Prova 1: Arreglar GaussianNB suavitzant les campanes (var_smoothing)
grid_gnb = GridSearchCV(
    GaussianNB(),
    param_grid={'var_smoothing': np.logspace(-9, 1, 15)},
    cv=cv5, scoring=f1_scorer, n_jobs=-1
)
grid_gnb.fit(X_train, y_train)
pred_gnb_smooth = grid_gnb.best_estimator_.predict(X_test)

print("--- A) GAUSSIAN NB AMB VAR_SMOOTHING ---")
print("Millor var_smoothing:", grid_gnb.best_params_)
print(f"F1 CV: {grid_gnb.best_score_:.4f} | Validació -> Accuracy: {accuracy_score(y_test, pred_gnb_smooth):.4f}, F1: {f1_score(y_test, pred_gnb_smooth, zero_division=0):.4f}")

# B) Prova 2: BernoulliNB (dissenyat per a columnes binàries 0/1)
grid_bnb = GridSearchCV(
    BernoulliNB(binarize=0.0),
    param_grid={'alpha': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]},
    cv=cv5, scoring=f1_scorer, n_jobs=-1
)
grid_bnb.fit(X_train, y_train)
best_bnb = grid_bnb.best_estimator_

# Cerca del llindar òptim en 5-fold CV per a BernoulliNB
lth_bnb, f1_bnb_cv, acc_bnb_cv = [], [], []
for tr_idx, val_idx in cv5.split(X_train, y_train):
    clf_tmp = BernoulliNB(**grid_bnb.best_params_, binarize=0.0).fit(X_train[tr_idx], y_train[tr_idx])
    probs_val = clf_tmp.predict_proba(X_train[val_idx])[:, 1]
    res = np.array([[th, f1_score(y_train[val_idx], (probs_val > th).astype(int), zero_division=0)]
                    for th in np.linspace(0.05, 0.50, 46)])
    best_th_fold = res[np.argmax(res[:, 1]), 0]
    lth_bnb.append(best_th_fold)
    pred_fold = (probs_val > best_th_fold).astype(int)
    f1_bnb_cv.append(f1_score(y_train[val_idx], pred_fold, zero_division=0))
    acc_bnb_cv.append(accuracy_score(y_train[val_idx], pred_fold))

th_bnb = np.mean(lth_bnb)
cv_f1_bnb, cv_acc_bnb = np.mean(f1_bnb_cv), np.mean(acc_bnb_cv)

# Avaluació final de BernoulliNB sobre el conjunt de validació (X_test)
probs_test_bnb = best_bnb.predict_proba(X_test)[:, 1]
pred_bnb_opt = (probs_test_bnb > th_bnb).astype(int)

print(f"\n--- B) BERNOULLI NB MILLORAT (alpha={grid_bnb.best_params_['alpha']}, llindar={th_bnb:.3f}) ---")
print(f"CV 5-fold -> Accuracy: {cv_acc_bnb:.4f} | F1 (classe 1): {cv_f1_bnb:.4f}")
print("Matriu de confusió (Validació):")
print(confusion_matrix(y_test, pred_bnb_opt))
print(f"Accuracy Validació: {accuracy_score(y_test, pred_bnb_opt):.4f}")
print(classification_report(y_test, pred_bnb_opt))

# %% [markdown]
# ## 5. Model 2: K-Nearest Neighbors (K-NN)

# %%
import sklearn.neighbors as nb
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, accuracy_score

y_train_np_knn = np.asarray(y_train)

# 5.1. Impacte de la normalització en K-NN (k=5 per defecte, sobre Train en CV)
cv_knn_raw = cross_val_score(nb.KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
                             X=X_train_raw_np, y=y_train, cv=cv5, scoring='f1')
cv_knn_std = cross_val_score(nb.KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
                             X=X_train, y=y_train, cv=cv5, scoring='f1')

print("--- IMPACTE DE LA NORMALITZACIÓ EN K-NN (k=5, 5-fold CV) ---")
print(f"F1-score SENSE normalitzar: {np.mean(cv_knn_raw):.4f}")
print(f"F1-score AMB StandardScaler: {np.mean(cv_knn_std):.4f}")

# 5.2. Eliminació de característiques irrellevants amb Mutual Information (SENSE data leakage)
# Calculem Mutual Information DINS de cada fold de la CV (només sobre els 4/5 d'entrenament)
print("\nCalculant Mutual Information dins de cada fold de la CV (sense fuga de dades)...")
folds_mi = []
for fold_i, (tr_idx, va_idx) in enumerate(cv5.split(X_train, y_train_np_knn), 1):
    mi_fold = mutual_info_classif(X_train[tr_idx], y_train_np_knn[tr_idx], random_state=42)
    sorted_fold = np.argsort(mi_fold)[::-1]
    folds_mi.append((tr_idx, va_idx, sorted_fold))
    print(f"  Fold {fold_i}/5 calculat.")

k_feats_list = sorted(list(set([k for k in [5, 10, 15, 20, 30, 40, X_train.shape[1]] if k <= X_train.shape[1]])))
f1_by_nfeats, acc_by_nfeats = [], []

for kf in k_feats_list:
    scores_f1, scores_acc = [], []
    for tr_idx, va_idx, sorted_fold in folds_mi:
        cols = sorted_fold[:kf]
        clf_tmp = nb.KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
        clf_tmp.fit(X_train[tr_idx][:, cols], y_train_np_knn[tr_idx])
        preds_va = clf_tmp.predict(X_train[va_idx][:, cols])
        scores_f1.append(f1_score(y_train_np_knn[va_idx], preds_va, pos_label=1, zero_division=0))
        scores_acc.append(accuracy_score(y_train_np_knn[va_idx], preds_va))
    f1_by_nfeats.append(np.mean(scores_f1))
    acc_by_nfeats.append(np.mean(scores_acc))
    print(f"  k_features={kf:2d} -> F1 CV: {np.mean(scores_f1):.4f} | Accuracy CV: {np.mean(scores_acc):.4f}")

plt.figure(figsize=(8, 4))
plt.plot(k_feats_list, f1_by_nfeats, marker='o')
plt.xlabel('Nombre de característiques seleccionades (SelectKBest)')
plt.ylabel('F1-score (classe 1) en 5-fold CV')
plt.title('Rendiment de K-NN segons selecció de característiques (sense leakage)')
plt.grid(True)
plt.tight_layout()
plt.show()

best_n_feats = k_feats_list[np.argmax(f1_by_nfeats)]
print(f"\nMillor nombre de característiques seleccionades per a K-NN: {best_n_feats}")

# Un cop escollit best_n_feats amb CV neta, calculem MI sobre tot Train per al model final (avaluat a Test)
mi_scores = mutual_info_classif(X_train, y_train_np_knn, random_state=42)
sorted_idx = np.argsort(mi_scores)[::-1]

print("\nTop 15 característiques més rellevants segons Mutual Information (sobre Train complet):")
for rank in range(min(15, len(feature_names))):
    idx_f = sorted_idx[rank]
    print(f"  {rank+1:2d}. {feature_names[idx_f]}: {mi_scores[idx_f]:.5f}")

best_cols_idx = sorted_idx[:best_n_feats]
X_train_knn = X_train[:, best_cols_idx]
X_test_knn = X_test[:, best_cols_idx]

# %%
from types import SimpleNamespace
from sklearn.pipeline import make_pipeline
from sklearn.metrics import make_scorer, f1_score, accuracy_score

# Preparem les dades de cada fold amb les best_n_feats pròpies d'aquell fold (sense fuga de dades)
folds_knn_best = [
    (
        X_train[tr_idx][:, sorted_fold[:best_n_feats]],
        y_train_np_knn[tr_idx],
        X_train[va_idx][:, sorted_fold[:best_n_feats]],
        y_train_np_knn[va_idx]
    )
    for tr_idx, va_idx, sorted_fold in folds_mi
]

# 5.3. Cerca del millor paràmetre k i ponderació (uniform vs distance) amb gràfic (sense leakage)
def avaluar_knn_per_p(folds, k_vals, p_val):
    """Calcula Accuracy i F1 en 5-fold CV per a tots els k i weights ('uniform', 'distance')
    fent només una cerca de veïns (max_k) per fold."""
    max_k = max(k_vals)
    acc_u = {ki: [] for ki in k_vals}
    f1_u  = {ki: [] for ki in k_vals}
    acc_d = {ki: [] for ki in k_vals}
    f1_d  = {ki: [] for ki in k_vals}

    for X_tr_f, y_tr_f, X_va_f, y_va_f in folds:
        nn_max = nb.KNeighborsClassifier(n_neighbors=max_k, p=p_val, n_jobs=-1)
        nn_max.fit(X_tr_f, y_tr_f)
        dists, idxs = nn_max.kneighbors(X_va_f, n_neighbors=max_k, return_distance=True)
        neigh_y_all = y_tr_f[idxs]

        for ki in k_vals:
            y_k = neigh_y_all[:, :ki]
            d_k = dists[:, :ki]

            # Weights = 'uniform' (ki senar -> sense empats)
            pred_u = (y_k.sum(axis=1) > (ki / 2.0)).astype(int)
            acc_u[ki].append(accuracy_score(y_va_f, pred_u))
            f1_u[ki].append(f1_score(y_va_f, pred_u, pos_label=1, zero_division=0))

            # Weights = 'distance' (mateixa regla que scikit-learn quan hi ha distància 0)
            zero_mask = (d_k == 0.0)
            has_zero = zero_mask.any(axis=1, keepdims=True)
            with np.errstate(divide='ignore'):
                w = np.where(has_zero, zero_mask.astype(float), 1.0 / d_k)
            pred_d = (np.sum(w * (y_k == 1), axis=1) > np.sum(w * (y_k == 0), axis=1)).astype(int)

            acc_d[ki].append(accuracy_score(y_va_f, pred_d))
            f1_d[ki].append(f1_score(y_va_f, pred_d, pos_label=1, zero_division=0))

    return {
        'uniform':  {ki: (float(np.mean(f1_u[ki])), float(np.mean(acc_u[ki]))) for ki in k_vals},
        'distance': {ki: (float(np.mean(f1_d[ki])), float(np.mean(acc_d[ki]))) for ki in k_vals},
    }

k_values = list(range(1, 30, 2))
res_knn_p2 = avaluar_knn_per_p(folds_knn_best, k_values, p_val=2)

lr_uniform_f1   = [res_knn_p2['uniform'][ki][0]  for ki in k_values]
lr_uniform_acc  = [res_knn_p2['uniform'][ki][1]  for ki in k_values]
lr_distance_f1  = [res_knn_p2['distance'][ki][0] for ki in k_values]
lr_distance_acc = [res_knn_p2['distance'][ki][1] for ki in k_values]

fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(13, 5))

ax1.plot(k_values, lr_uniform_acc, 'b-o', label='No weighting (uniform)')
ax1.plot(k_values, lr_distance_acc, 'r-s', label='Weighting (distance)')
ax1.set_xlabel('k (nombre de veïns)')
ax1.set_ylabel('Accuracy (5-fold CV)')
ax1.set_title('K-NN: Accuracy segons k')
ax1.legend()
ax1.grid(True)

ax2.plot(k_values, lr_uniform_f1, 'b-o', label='No weighting (uniform)')
ax2.plot(k_values, lr_distance_f1, 'r-s', label='Weighting (distance)')
ax2.set_xlabel('k (nombre de veïns)')
ax2.set_ylabel('F1-score classe 1 (5-fold CV)')
ax2.set_title('K-NN: F1-score segons k')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

# 5.4. Cerca d'hiperparàmetres (incloent p=1 Manhattan, p=2 Euclidiana) sense leakage
f1_scorer = make_scorer(f1_score, pos_label=1, zero_division=0)

# Només calculem p=1 (Manhattan); p=2 (Euclidiana) es reutilitza de 5.3
res_knn_p1 = avaluar_knn_per_p(folds_knn_best, k_values, p_val=1)
resultats_per_p = {1: res_knn_p1, 2: res_knn_p2}

best_f1_gs = -1.0
best_acc_gs = 0.0
best_params_knn = None

for p_val in [1, 2]:
    for w_val in ('uniform', 'distance'):
        for ki in k_values:
            mean_f1, mean_acc = resultats_per_p[p_val][w_val][ki]
            if mean_f1 > best_f1_gs:
                best_f1_gs = mean_f1
                best_acc_gs = mean_acc
                best_params_knn = {'n_neighbors': ki, 'weights': w_val, 'p': p_val}

cv_f1_knn  = best_f1_gs
cv_acc_knn = best_acc_gs
grid_knn = SimpleNamespace(best_params_=best_params_knn)

print("--- GRID SEARCH K-NN (Optimitzat per F1-score classe 1, sense leakage) ---")
print("Millors paràmetres:", grid_knn.best_params_)
print(f"Millor F1-score en 5-fold CV: {cv_f1_knn:.4f} | Accuracy mitjana CV: {cv_acc_knn:.4f}")

# 5.5. Prova comparativa amb reducció PCA i LDA dins de Pipeline (SENSE data leakage)
n_comp_pca = PCA(n_components=0.90).fit(X_train).n_components_
print(f"\nPCA (90% variància) redueix aproximadament de {X_train.shape[1]} a {n_comp_pca} components.")

pipe_pca_knn = make_pipeline(
    PCA(n_components=0.90),
    nb.KNeighborsClassifier(**grid_knn.best_params_, n_jobs=-1)
)
cv_knn_pca = cross_val_score(pipe_pca_knn, X=X_train, y=y_train, cv=cv5, scoring=f1_scorer)
print(f"F1-score CV K-NN amb PCA (90% var): {np.mean(cv_knn_pca):.4f}")

pipe_lda_knn = make_pipeline(
    LinearDiscriminantAnalysis(n_components=1),
    nb.KNeighborsClassifier(**grid_knn.best_params_, n_jobs=-1)
)
cv_knn_lda = cross_val_score(pipe_lda_knn, X=X_train, y=y_train, cv=cv5, scoring=f1_scorer)
print(f"F1-score CV K-NN amb LDA (1 comp): {np.mean(cv_knn_lda):.4f}")

# 5.6. Avaluació final del millor K-NN sobre el conjunt de VALIDACIÓ (X_test, y_test)
best_knn = nb.KNeighborsClassifier(**grid_knn.best_params_, n_jobs=-1)
best_knn.fit(X_train_knn, y_train)
pred_knn = best_knn.predict(X_test_knn)

print("\n--- RESULTATS FINALS K-NN A VALIDACIÓ ---")
print(confusion_matrix(y_test, pred_knn))
print(f"Accuracy a Validació: {accuracy_score(y_test, pred_knn):.4f}")
print(classification_report(y_test, pred_knn))
print(f"Accuracy mitjana 5-fold CV (millor K-NN, {grid_knn.best_params_}): {cv_acc_knn:.4f}")

# %% [markdown]
# ## 6. Model 3: Arbres de Decisió

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import sklearn.model_selection as cv
from sklearn import tree
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix
from statsmodels.stats.proportion import proportion_confint
# %matplotlib inline

n_cv = 5
cv5 = cv.StratifiedKFold(n_splits=n_cv, shuffle=True, random_state=42)

# 6.1. Arbre base sense podar

# Assegurem format uniforme (funciona tant si X_train és DataFrame com array de NumPy)
if 'feature_names' not in globals(): feature_names = list(X_train.columns) if hasattr(X_train, 'columns') else [f'var_{i}' for i in range(X_train.shape[1])]
X_train_np = X_train.values if hasattr(X_train, 'values') else np.asarray(X_train)
X_test_np  = X_test.values  if hasattr(X_test, 'values')  else np.asarray(X_test)
y_train_np = y_train.values if hasattr(y_train, 'values') else np.asarray(y_train)
y_test_np  = y_test.values  if hasattr(y_test, 'values')  else np.asarray(y_test)

# 1. Arbre base (sense podar, amb class_weight='balanced' pel desbalanceig 91%/9%)
clf = tree.DecisionTreeClassifier(criterion='entropy', class_weight='balanced', random_state=1)
clf = clf.fit(X_train_np, y_train_np)
pred = clf.predict(X_test_np)

# Obtain accuracy score of learned classifier on test data
print("=== ARBRE BASE (SENSE PODAR) ===")
print(clf.score(X_test_np, y_test_np))
print(confusion_matrix(y_test_np, pred))
print()
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred))
print()
print(sklearn.metrics.classification_report(y_test_np, pred))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# %%
# 6.2. Poda manual i visualització de l'arbre

# Prova de poda manual (min_impurity_decrease i max_depth)
clf = tree.DecisionTreeClassifier(
    criterion='entropy',
    min_samples_split=20,
    min_impurity_decrease=0.005,
    max_depth=5,
    class_weight='balanced',
    random_state=1
)
clf = clf.fit(X_train_np, y_train_np)
pred = clf.predict(X_test_np)

print("=== ARBRE AMB PODA MANUAL ===")
print(clf.score(X_test_np, y_test_np))
print(confusion_matrix(y_test_np, pred))
print()
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred))
print()
print(sklearn.metrics.classification_report(y_test_np, pred))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

fig = plt.gcf()
fig.set_size_inches(18, 8)
tree.plot_tree(clf, feature_names=feature_names, class_names=['Classe 0', 'Classe 1'], max_depth=3, filled=True, rounded=True, fontsize=9)
fig.savefig('../results/tree.png', bbox_inches='tight')
plt.show()

# %%
# 6.3. Ajust d'hiperparàmetres amb GridSearchCV i model definitiu

# Busquem els millors paràmetres (min_impurity_decrease, min_samples_split)
# amb els necessaris per controlar la mida (criterion, max_depth, min_samples_leaf)
params = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [4, 6, 8, 10, 12],
    'min_samples_split': [2, 20, 50],
    'min_samples_leaf': [20, 50, 100],
    'min_impurity_decrease': [0.0, 0.0005, 0.001, 0.005]
}

# Fem servir el mateix StratifiedKFold(n_splits=5, shuffle=True, random_state=42) unificat
grid_dt = GridSearchCV(
    tree.DecisionTreeClassifier(class_weight='balanced', random_state=1),
    param_grid=params,
    cv=cv5,
    scoring={'f1': 'f1', 'accuracy': 'accuracy'},
    refit='f1',
    n_jobs=-1
)
grid_dt.fit(X_train_np, y_train_np)
cv_f1_dt  = float(grid_dt.cv_results_['mean_test_f1'][grid_dt.best_index_])
cv_acc_dt = float(grid_dt.cv_results_['mean_test_accuracy'][grid_dt.best_index_])
print("Best Params=", grid_dt.best_params_, "F1 CV=", round(cv_f1_dt, 4), "Acc CV=", round(cv_acc_dt, 4))

# Re-entrenem el millor arbre amb best_params_
parval = grid_dt.best_params_
clf_dt = tree.DecisionTreeClassifier(
    criterion=parval['criterion'],
    max_depth=parval['max_depth'],
    min_samples_split=parval['min_samples_split'],
    min_samples_leaf=parval['min_samples_leaf'],
    min_impurity_decrease=parval['min_impurity_decrease'],
    class_weight='balanced',
    random_state=1
)
clf_dt = clf_dt.fit(X_train_np, y_train_np)
pred_dt = clf_dt.predict(X_test_np)

print("\n=== MILLOR ARBRE DE DECISIÓ (TEST / VALIDACIÓ) ===")
print(clf_dt.score(X_test_np, y_test_np))
print(confusion_matrix(y_test_np, pred_dt))
print()
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred_dt))
print()
print(sklearn.metrics.classification_report(y_test_np, pred_dt))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_dt)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# %%
# 6.3b. Visualització de l'Arbre de Decisió òptim (Figura 5)

plt.figure(figsize=(24, 11))
tree.plot_tree(
    clf_dt,
    feature_names=feature_names,
    class_names=['0 (No <30)', '1 (<30)'],
    filled=True,
    rounded=True,
    node_ids=True,
    fontsize=9
)
plt.title(
    f"Arbre de Decisió òptim ({clf_dt.criterion}, max_depth={clf_dt.get_depth()}, {clf_dt.get_n_leaves()} fulles)",
    fontsize=14
)
plt.tight_layout()
plt.savefig('../results/figura5_arbre_optim.png', dpi=200, bbox_inches='tight')
plt.show()

# %%
# 6.4. Extracció de regles, verificació amb 3 pacients reals (TP, TN, FP) i puresa de fulles

# 1. Regles més rellevants en text (primers 3 nivells)
print("=== REGLES PRINCIPALS DE L'ARBRE (max_depth=3) ===")
print(tree.export_text(clf_dt, feature_names=feature_names, max_depth=3))

# 2. Verificació amb exemples reals de validació: 1 TP, 1 TN i 1 FP
idx_tp = np.where((y_test_np == 1) & (pred_dt == 1))[0]
idx_tn = np.where((y_test_np == 0) & (pred_dt == 0))[0]
idx_fp = np.where((y_test_np == 0) & (pred_dt == 1))[0]

exemples = []
if len(idx_tp) > 0: exemples.append(("Veritable Positiu (TP)", idx_tp[0]))
if len(idx_tn) > 0: exemples.append(("Veritable Negatiu (TN)", idx_tn[0]))
if len(idx_fp) > 0: exemples.append(("Fals Positiu (FP)", idx_fp[0]))

print("=== TRAÇA DE 3 PACIENTS REALS DE VALIDACIÓ ===")
node_indicator = clf_dt.decision_path(X_test_np)
leaf_ids_test = clf_dt.apply(X_test_np)
feat_tree = clf_dt.tree_.feature
thresh_tree = clf_dt.tree_.threshold

for etiqueta, idx in exemples:
    nodes_camino = node_indicator.indices[node_indicator.indptr[idx]:node_indicator.indptr[idx + 1]]
    print(f"\n--- {etiqueta} (Pacient {idx} | Real={y_test_np[idx]}, Predit={pred_dt[idx]}) ---")
    for node_id in nodes_camino:
        if leaf_ids_test[idx] == node_id:
            prob_1 = clf_dt.predict_proba(X_test_np[idx:idx+1])[0, 1]
            print(f"  -> Arriba a la FULLA {node_id} (prob. ponderada classe 1 = {prob_1:.2f})")
            continue
        nom_var = feature_names[feat_tree[node_id]]
        val = X_test_np[idx, feat_tree[node_id]]
        llindar = thresh_tree[node_id]
        signe = "<=" if val <= llindar else ">"
        print(f"  Node {node_id}: {nom_var} = {val:.2f} {signe} {llindar:.2f}")

# 3. Anàlisi de la mescla de classes (puresa REAL sobre els pacients de validació)
df_fulles = pd.DataFrame({'fulla': leaf_ids_test, 'real': y_test_np, 'predit': pred_dt})
resum_fulles = df_fulles.groupby('fulla').agg(
    n_pacients=('real', 'count'),
    classe_0=('real', lambda s: (s == 0).sum()),
    classe_1=('real', lambda s: (s == 1).sum()),
    prediccio_fulla=('predit', 'first')
).reset_index()

resum_fulles['puresa_%'] = 100 * resum_fulles[['classe_0', 'classe_1']].max(axis=1) / resum_fulles['n_pacients']
puresa_mitjana = np.average(resum_fulles['puresa_%'], weights=resum_fulles['n_pacients'])

print("\n=== ANÀLISI DE PURESA A LES FULLES (VALIDACIÓ) ===")
print(f"Fulles utilitzades: {len(resum_fulles)} | Puresa mitjana ponderada: {puresa_mitjana:.2f}%")

resum_fulles['reingres_%'] = 100 * resum_fulles['classe_1'] / resum_fulles['n_pacients']
print("\nTaula completa de les fulles (de més pura a més mesclada):")
print(resum_fulles.sort_values(by=['puresa_%', 'n_pacients'], ascending=[False, False]).to_string(index=False))

# %% [markdown]
# ## 7. Model 4: SVM — Support Vector Machines

# %%
import time
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.model_selection import validation_curve
from sklearn.utils.class_weight import compute_class_weight

# 7.1. Normalització, LinearSVM (LinearSVC sobre TOT Train) i Validation Curve

# 1. Normalització
scaler = StandardScaler().fit(X_train_np)
X_train_sc = scaler.transform(X_train_np)
X_test_sc  = scaler.transform(X_test_np)

# 2. MÈTODE D'ACCELERACIÓ 1: LinearSVC (dual=False) sobre TOTES les 55.989 files
t0 = time.time()
Cs = np.logspace(-3, 2, num=6, base=10.0)   # Diferents ordres de magnitud de C
param_grid = {'C': Cs}
grid_search = GridSearchCV(
    LinearSVC(class_weight='balanced', dual=False, max_iter=5000, random_state=1),
    param_grid,
    cv=cv5,
    scoring={'f1': 'f1', 'accuracy': 'accuracy'},
    refit='f1',
    n_jobs=-1
)
grid_search.fit(X_train_sc, y_train_np)
t_lsvc = time.time() - t0

cv_f1_lsvc  = float(grid_search.cv_results_['mean_test_f1'][grid_search.best_index_])
cv_acc_lsvc = float(grid_search.cv_results_['mean_test_accuracy'][grid_search.best_index_])

# Gràfica de la CV segons C
scores = grid_search.cv_results_['mean_test_f1']
plt.semilogx(Cs, scores, 'o-')
plt.xlabel('C')
plt.ylabel('F1 score (CV)')
plt.title('LinearSVC (TOT Train): F1 en CV segons C')
plt.show()

parval_lsvc = grid_search.best_params_
clf_lsvc = LinearSVC(C=parval_lsvc['C'], class_weight='balanced', dual=False, max_iter=5000, random_state=1)
clf_lsvc.fit(X_train_sc, y_train_np)
pred_lsvc = clf_lsvc.predict(X_test_sc)

print(f"=== LINEAR SVM (LinearSVC sobre TOT Train) | Temps: {t_lsvc:.1f}s ===")
print("Best value of parameter C found:", parval_lsvc, f"| F1 CV: {cv_f1_lsvc:.4f} | Acc CV: {cv_acc_lsvc:.4f}")
print("Confusion matrix on test set:\n", sklearn.metrics.confusion_matrix(y_test_np, pred_lsvc))
print("\nAccuracy on test set:", sklearn.metrics.accuracy_score(y_test_np, pred_lsvc))
print(sklearn.metrics.classification_report(y_test_np, pred_lsvc))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_lsvc)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# 3. Validation Curve
def plot_validation_curve(parameter_values, train_scores, validation_scores):
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    validation_scores_mean = np.mean(validation_scores, axis=1)
    validation_scores_std = np.std(validation_scores, axis=1)

    plt.fill_between(parameter_values, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1, color="r")
    plt.fill_between(parameter_values, validation_scores_mean - validation_scores_std,
                     validation_scores_mean + validation_scores_std, alpha=0.1, color="g")
    plt.plot(parameter_values, train_scores_mean, 'o-', color="r", label="Training score")
    plt.plot(parameter_values, validation_scores_mean, 'o-', color="g", label="Cross-validation score")
    plt.ylim(max(0, validation_scores_mean.min() - 0.1), min(1, train_scores_mean.max() + 0.1))
    plt.legend(loc=4)

training_scores, test_scores = validation_curve(
    LinearSVC(class_weight='balanced', dual=False, max_iter=5000, random_state=1),
    X_train_sc, y_train_np, param_name="C", param_range=Cs, cv=cv5, scoring='f1', n_jobs=-1
)
plot_validation_curve(range(len(Cs)), training_scores, test_scores)
plt.xticks(range(len(Cs)), Cs, rotation='vertical')
plt.title('Validation Curve LinearSVC (F1)')
plt.show()

# %%
# 7.2. Submostra estratificada i Kernel Polinòmic (degree=2)

# MÈTODE D'ACCELERACIÓ 2: Submostra estratificada de 10.000 registres (manté exactament 91%/9%)
mida_submostra = min(10000, len(y_train_np))

X_sub, _, X_sub_raw, _, y_sub, _ = cv.train_test_split(
    X_train_sc, X_train_raw_np, y_train_np, train_size=mida_submostra, stratify=y_train_np, random_state=1
)

# Funció auxiliar per comptar slacks exactes quan fem servir class_weight='balanced'
# (ja que el límit superior de |dual_coef_| és C * pes_de_la_classe)
def comptar_slacks(model_svc, C_val, y_tr):
    cw = compute_class_weight('balanced', classes=model_svc.classes_, y=y_tr)
    limits = np.concatenate([
        np.full(model_svc.n_support_[0], C_val * cw[0]),
        np.full(model_svc.n_support_[1], C_val * cw[1])
    ])
    return int(np.sum(np.isclose(np.abs(model_svc.dual_coef_[0]), limits, rtol=1e-3)))

# Kernel Polinòmic de grau 2
t0 = time.time()
Cs_poly = np.logspace(-2, 2, num=5, base=10.0)
param_grid = {'C': Cs_poly}
grid_poly = GridSearchCV(
    SVC(kernel='poly', degree=2, class_weight='balanced', cache_size=500, random_state=1),
    param_grid, cv=cv5, scoring='f1', n_jobs=-1
)
grid_poly.fit(X_sub, y_sub)
t_poly = time.time() - t0

scores = grid_poly.cv_results_['mean_test_score']
plt.semilogx(Cs_poly, scores, 'o-')
plt.xlabel('C')
plt.ylabel('F1 score (CV)')
plt.title('SVM Poly (degree=2): F1 en CV segons C')
plt.show()

parval_poly = grid_poly.best_params_
knc_poly = SVC(kernel='poly', degree=2, C=parval_poly['C'], class_weight='balanced', cache_size=500, random_state=1)
knc_poly.fit(X_sub, y_sub)
pred_poly = knc_poly.predict(X_test_sc)

n_slacks_poly = comptar_slacks(knc_poly, parval_poly['C'], y_sub)
print(f"=== SVM POLINÒMICA (degree=2, submostra {mida_submostra}) | Temps: {t_poly:.1f}s ===")
print("Confusion matrix on test set:\n", sklearn.metrics.confusion_matrix(y_test_np, pred_poly))
print("\nAccuracy on test set:", sklearn.metrics.accuracy_score(y_test_np, pred_poly))
print(sklearn.metrics.classification_report(y_test_np, pred_poly))
print("Best combination of parameters found:", parval_poly)
print("Number of supports:", np.sum(knc_poly.n_support_), "(", n_slacks_poly, "of them have slacks)")
print("Prop. of supports:", round(np.sum(knc_poly.n_support_) / X_sub.shape[0], 4))

# %%
# 7.3. Kernel RBF amb mapa de calor matshow(scores)

# Ajust conjunt de C i gamma amb mapa de calor 2D
t0 = time.time()
gammas = [0.001, 0.01, 0.1, 1]
Cs_rbf = np.logspace(-1, 2, num=4, base=10.0)   # [0.1, 1.0, 10.0, 100.0]
param_grid = {'C': Cs_rbf, 'gamma': gammas}

grid_rbf = GridSearchCV(
    SVC(kernel='rbf', class_weight='balanced', cache_size=500, random_state=1),
    param_grid, cv=cv5, scoring={'f1': 'f1', 'accuracy': 'accuracy'}, refit='f1', n_jobs=-1
)
grid_rbf.fit(X_sub, y_sub)
t_rbf = time.time() - t0
parval_rbf = grid_rbf.best_params_

cv_f1_rbf  = float(grid_rbf.cv_results_['mean_test_f1'][grid_rbf.best_index_])
cv_acc_rbf = float(grid_rbf.cv_results_['mean_test_accuracy'][grid_rbf.best_index_])

# Mapa de calor (matshow)
scores = grid_rbf.cv_results_['mean_test_f1']
scores = np.array(scores).reshape(len(param_grid['C']), len(param_grid['gamma']))

plt.matshow(scores)
plt.xlabel('gamma')
plt.ylabel('C')
plt.colorbar()
plt.xticks(np.arange(len(param_grid['gamma'])), param_grid['gamma'], rotation='vertical')
plt.yticks(np.arange(len(param_grid['C'])), param_grid['C'])
plt.title('GridSearch SVM RBF (F1 CV)', pad=20)
plt.show()

print("Best combination of parameters found:", parval_rbf, f"| F1 CV (submostra): {cv_f1_rbf:.4f} | Acc CV (submostra): {cv_acc_rbf:.4f}")

# Apliquem la millor combinació al conjunt de test
knc_rbf = SVC(kernel='rbf', C=parval_rbf['C'], gamma=parval_rbf['gamma'], class_weight='balanced', cache_size=500, random_state=1)
knc_rbf.fit(X_sub, y_sub)
pred_svm_rbf = knc_rbf.predict(X_test_sc)

n_slacks_rbf = comptar_slacks(knc_rbf, parval_rbf['C'], y_sub)
print(f"\n=== SVM RBF (submostra {mida_submostra}) | Temps cerca: {t_rbf:.1f}s ===")
print("Confusion matrix on test set:\n", sklearn.metrics.confusion_matrix(y_test_np, pred_svm_rbf))
print("\nAccuracy on test set:", sklearn.metrics.accuracy_score(y_test_np, pred_svm_rbf))
print(sklearn.metrics.classification_report(y_test_np, pred_svm_rbf))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_svm_rbf)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))
print("\nNumber of supports:", np.sum(knc_rbf.n_support_), "(", n_slacks_rbf, "of them have slacks)")
print("Supports per classe [0, 1]:", knc_rbf.n_support_)
print("Prop. of supports:", round(np.sum(knc_rbf.n_support_) / X_sub.shape[0], 4))

# %%
# 7.4. Inspecció dels vectors de suport principals (pacients frontera)

# Recuperem els valors originals (sense escalar) per interpretar el perfil clínic dels vectors de suport
X_sub_orig = X_sub_raw
df_sub = pd.DataFrame(X_sub_orig, columns=feature_names)
df_sub['classe'] = y_sub
df_sub['es_suport'] = False
df_sub.iloc[knc_rbf.support_, df_sub.columns.get_loc('es_suport')] = True

print("=== PERFIL MITJÀ: VECTORS DE SUPORT (FRONTERA) VS NO-SUPORTS ===")
perfil = df_sub.groupby('es_suport')[feature_names].mean().T
perfil.columns = ['Mitjana No-Suports', 'Mitjana Suports (Frontera)']
perfil['Diferència'] = perfil['Mitjana Suports (Frontera)'] - perfil['Mitjana No-Suports']
print(perfil.round(3))

# Els 5 pacients més propers a l'hiperplà de decisió (|decision_function| ≈ 0)
distancies = np.abs(knc_rbf.decision_function(X_sub[knc_rbf.support_]))
idx_frontera = knc_rbf.support_[np.argsort(distancies)[:5]]

print("\n=== ELS 5 VECTORS DE SUPORT PRINCIPALS (MÉS A LA FRONTERA) ===")
print(df_sub.iloc[idx_frontera][feature_names + ['classe']].round(2).to_string())

# %%
# 7.5. Partició en 5 SVMs + Majority Vote (100% de Train!)

# MÈTODE D'ACCELERACIÓ 3:
# Dividim les 55.989 files de train en 5 blocs estratificats,
# entrenem 5 SVM RBF (una per bloc) i combinem les prediccions per Majority Vote!
t0 = time.time()
n_blocs = 5
skf_blocs = cv.StratifiedKFold(n_splits=n_blocs, shuffle=True, random_state=1)

svms_blocs = []
preds_blocs = []

for i, (_, idx_bloc) in enumerate(skf_blocs.split(X_train_sc, y_train_np)):
    # Cada bloc conté 1/5 de les dades de train mantenint el 91%/9%
    svm_i = SVC(
        kernel='rbf',
        C=parval_rbf['C'],
        gamma=parval_rbf['gamma'],
        class_weight='balanced',
        cache_size=500,
        random_state=1
    )
    svm_i.fit(X_train_sc[idx_bloc], y_train_np[idx_bloc])
    svms_blocs.append(svm_i)
    preds_blocs.append(svm_i.predict(X_test_sc))
    print(f"Bloc {i+1}/{n_blocs} entrenat ({len(idx_bloc)} files) | Suports: {np.sum(svm_i.n_support_)} ({100*np.sum(svm_i.n_support_)/len(idx_bloc):.1f}%)")

# Majority Vote entre les 5 SVMs (classe 1 si almenys 3 de les 5 voten 1)
preds_mat = np.array(preds_blocs)
pred_svm_ens = (np.sum(preds_mat, axis=0) >= (n_blocs / 2)).astype(int)
t_ens = time.time() - t0

print(f"\n=== ENSEMBLE DE {n_blocs} SVMs RBF (100% DE TRAIN VIA MAJORITY VOTE) | Temps: {t_ens:.1f}s ===")
print("Confusion matrix on test set:\n", sklearn.metrics.confusion_matrix(y_test_np, pred_svm_ens))
print("\nAccuracy on test set:", sklearn.metrics.accuracy_score(y_test_np, pred_svm_ens))
print(sklearn.metrics.classification_report(y_test_np, pred_svm_ens))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_svm_ens)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# %% [markdown]
# ## 8. Model 5: Meta-aprenentatge

# %%
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import cross_val_score, cross_validate, StratifiedKFold
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, VotingClassifier

# 8.1. Bagging (normal lb vs forced variance max_features=0.35 lb2)

# Llista d'estimadors (adaptada a 55.989 files; n_cv=5 unificat per a tots els models)
n_ests = [1, 5, 10, 20, 50, 100]
n_cv = 5
cv5 = StratifiedKFold(n_splits=n_cv, shuffle=True, random_state=42)

# Arbre base balancejat i amb profunditat controlada
base_dt = tree.DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, class_weight='balanced', random_state=1)

print("=== BAGGING DT (normal) ===")
lb, lb_acc = [], []
for nest in n_ests:
    res_cv = cross_validate(
        BaggingClassifier(estimator=base_dt, n_estimators=nest, max_samples=0.7, n_jobs=-1, random_state=1),
        X_train_np, y_train_np, cv=cv5, scoring=['accuracy', 'f1']
    )
    f1_m, acc_m = float(res_cv['test_f1'].mean()), float(res_cv['test_accuracy'].mean())
    print("F1: %0.3f | Acc: %0.3f [%s]" % (f1_m, acc_m, nest))
    lb.append(f1_m)
    lb_acc.append(acc_m)

print("\n=== BAGGING DT forced variance (max_features=0.35) ===")
lb2, lb2_acc = [], []
for nest in n_ests:
    res_cv = cross_validate(
        BaggingClassifier(estimator=base_dt, n_estimators=nest, max_samples=0.7, max_features=0.35, n_jobs=-1, random_state=1),
        X_train_np, y_train_np, cv=cv5, scoring=['accuracy', 'f1']
    )
    f1_m, acc_m = float(res_cv['test_f1'].mean()), float(res_cv['test_accuracy'].mean())
    print("F1: %0.3f | Acc: %0.3f [%s]" % (f1_m, acc_m, nest))
    lb2.append(f1_m)
    lb2_acc.append(acc_m)

# Escollim automàticament la millor configuració de Bagging i l'avaluem en test
if max(lb2) >= max(lb):
    best_idx_bag = int(np.argmax(lb2))
    best_n_bag = n_ests[best_idx_bag]
    cv_f1_bag, cv_acc_bag = lb2[best_idx_bag], lb2_acc[best_idx_bag]
    clf_bag = BaggingClassifier(estimator=base_dt, n_estimators=best_n_bag, max_samples=0.7, max_features=0.35, n_jobs=-1, random_state=1)
    tipus_bag = f"Bagging forced variance (max_features=0.35, n={best_n_bag})"
else:
    best_idx_bag = int(np.argmax(lb))
    best_n_bag = n_ests[best_idx_bag]
    cv_f1_bag, cv_acc_bag = lb[best_idx_bag], lb_acc[best_idx_bag]
    clf_bag = BaggingClassifier(estimator=base_dt, n_estimators=best_n_bag, max_samples=0.7, n_jobs=-1, random_state=1)
    tipus_bag = f"Bagging normal (n={best_n_bag})"

clf_bag.fit(X_train_np, y_train_np)
pred_bag = clf_bag.predict(X_test_np)

print(f"\n=== MILLOR BAGGING EN TEST: {tipus_bag} ===")
print(confusion_matrix(y_test_np, pred_bag))
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred_bag))
print(sklearn.metrics.classification_report(y_test_np, pred_bag))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_bag)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# %%
# 8.2. Random Forest + feature_importances_ + SelectFromModel

from sklearn.feature_selection import SelectFromModel

print("=== RANDOM FOREST (class_weight='balanced_subsample') ===")
lrf, lrf_acc = [], []
for nest in n_ests:
    res_cv = cross_validate(
        RandomForestClassifier(n_estimators=nest, max_depth=12, min_samples_leaf=20, class_weight='balanced_subsample', n_jobs=-1, random_state=1),
        X_train_np, y_train_np, cv=cv5, scoring=['accuracy', 'f1']
    )
    f1_m, acc_m = float(res_cv['test_f1'].mean()), float(res_cv['test_accuracy'].mean())
    print("F1: %0.3f | Acc: %0.3f [%s]" % (f1_m, acc_m, nest))
    lrf.append(f1_m)
    lrf_acc.append(acc_m)

# Entrenem el millor Random Forest i l'avaluem en test
best_idx_rf = int(np.argmax(lrf))
best_n_rf = n_ests[best_idx_rf]
cv_f1_rf, cv_acc_rf = lrf[best_idx_rf], lrf_acc[best_idx_rf]
clf_rf = RandomForestClassifier(
    n_estimators=best_n_rf, max_depth=12, min_samples_leaf=20,
    class_weight='balanced_subsample', n_jobs=-1, random_state=1
)
clf_rf.fit(X_train_np, y_train_np)
pred_rf = clf_rf.predict(X_test_np)

print(f"\n=== MILLOR RANDOM FOREST EN TEST (n_estimators={best_n_rf}) ===")
print(confusion_matrix(y_test_np, pred_rf))
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred_rf))
print(sklearn.metrics.classification_report(y_test_np, pred_rf))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_rf)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# Feature Importance
print("\nFeature importances:")
importancies = pd.Series(clf_rf.feature_importances_, index=feature_names).sort_values(ascending=True)
print(importancies.sort_values(ascending=False).round(4))

top_n = min(15, len(importancies))
plt.figure(figsize=(10, 6))
importancies.tail(top_n).plot(kind='barh', color='steelblue')
plt.title(f"Top {top_n} variables més importants (Random Forest)")
plt.xlabel("Importància relativa")
plt.tight_layout()
plt.show()

# Feature Selection amb SelectFromModel
model_fs = SelectFromModel(clf_rf, prefit=True, threshold='median')
X_train_fs = model_fs.transform(X_train_np)
vars_sel = [f for f, keep in zip(feature_names, model_fs.get_support()) if keep]
print(f"\n=== FEATURE SELECTION (SelectFromModel, threshold='median') ===")
print(f"Columnes originals: {X_train_np.shape[1]} -> Seleccionades: {X_train_fs.shape[1]}")
print("Variables seleccionades:", vars_sel)
print("F1 CV Arbre de Decisió (totes les variables):     ", round(np.mean(cross_val_score(clf_dt, X_train_np, y_train_np, cv=cv5, scoring='f1', n_jobs=-1)), 4))
print("F1 CV Arbre de Decisió (només vars seleccionades):", round(np.mean(cross_val_score(clf_dt, X_train_fs, y_train_np, cv=cv5, scoring='f1', n_jobs=-1)), 4))

# %%
# 8.2.2. Prova exploratòria Random Forest amb llindar 0.4 (descartada per al bloc 10, bloc de comparativa de resultats)
probs_rf = clf_rf.predict_proba(X_test_np)[:, 1]
pred_rf_04 = (probs_rf >= 0.4).astype(int)

print(f"\n=== PROVA EXPLORATÒRIA RANDOM FOREST (llindar=0.4, n_estimators={best_n_rf}) ===")
print(confusion_matrix(y_test_np, pred_rf_04))
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred_rf_04))
print(sklearn.metrics.classification_report(y_test_np, pred_rf_04))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_rf_04)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# %%
# 8.3. AdaBoost (Decision Stumps lboo vs Arbres més profunds lboodt)

print("=== ADABOOST: Decision Stumps (max_depth=1, balanced) ===")
stump = tree.DecisionTreeClassifier(max_depth=1, class_weight='balanced', random_state=1)
lboo, lboo_acc = [], []
for nest in n_ests:
    res_cv = cross_validate(
        AdaBoostClassifier(estimator=stump, n_estimators=nest, learning_rate=0.5, random_state=1),
        X_train_np, y_train_np, cv=cv5, scoring=['accuracy', 'f1'], n_jobs=-1
    )
    f1_m, acc_m = float(res_cv['test_f1'].mean()), float(res_cv['test_accuracy'].mean())
    print("F1: %0.3f | Acc: %0.3f [%s]" % (f1_m, acc_m, nest))
    lboo.append(f1_m)
    lboo_acc.append(acc_m)

print("\n=== ADABOOST: Arbres profunditat 3 (max_depth=3, balanced) ===")
dt_weak = tree.DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=1)
lboodt, lboodt_acc = [], []
for nest in n_ests:
    res_cv = cross_validate(
        AdaBoostClassifier(estimator=dt_weak, n_estimators=nest, learning_rate=0.5, random_state=1),
        X_train_np, y_train_np, cv=cv5, scoring=['accuracy', 'f1'], n_jobs=-1
    )
    f1_m, acc_m = float(res_cv['test_f1'].mean()), float(res_cv['test_accuracy'].mean())
    print("F1: %0.3f | Acc: %0.3f [%s]" % (f1_m, acc_m, nest))
    lboodt.append(f1_m)
    lboodt_acc.append(acc_m)

# Escollim la millor versió d'AdaBoost i l'avaluem en test
if max(lboodt) > max(lboo):
    best_idx_ada = int(np.argmax(lboodt))
    best_n_ada = n_ests[best_idx_ada]
    cv_f1_ada, cv_acc_ada = lboodt[best_idx_ada], lboodt_acc[best_idx_ada]
    clf_ada = AdaBoostClassifier(estimator=dt_weak, n_estimators=best_n_ada, learning_rate=0.5, random_state=1)
    tipus_ada = f"AdaBoost DT depth=3 (n={best_n_ada})"
else:
    best_idx_ada = int(np.argmax(lboo))
    best_n_ada = n_ests[best_idx_ada]
    cv_f1_ada, cv_acc_ada = lboo[best_idx_ada], lboo_acc[best_idx_ada]
    clf_ada = AdaBoostClassifier(estimator=stump, n_estimators=best_n_ada, learning_rate=0.5, random_state=1)
    tipus_ada = f"AdaBoost Dec. Stumps (n={best_n_ada})"

clf_ada.fit(X_train_np, y_train_np)
pred_ada = clf_ada.predict(X_test_np)

print(f"\n=== MILLOR ADABOOST EN TEST: {tipus_ada} ===")
print(confusion_matrix(y_test_np, pred_ada))
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred_ada))
print(sklearn.metrics.classification_report(y_test_np, pred_ada))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_ada)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# %%
# 8.3.2 XGBoost i comparativa en dades

from xgboost import XGBClassifier

# Factor de balanceig equivalent a class_weight='balanced' (calculat només sobre Train)
scale_pos = float(np.sum(y_train_np == 0)) / np.sum(y_train_np == 1)
print(f"Factor de balanceig XGBoost (scale_pos_weight): {scale_pos:.2f}")

print("\n=== XGBOOST: max_depth=3 ===")
lxgb3, lxgb3_acc = [], []
for nest in n_ests:
    res_cv = cross_validate(
        XGBClassifier(
            n_estimators=nest, max_depth=3, learning_rate=0.1,
            scale_pos_weight=scale_pos, eval_metric='logloss',
            tree_method='hist', n_jobs=-1, random_state=1
        ),
        X_train_np, y_train_np, cv=cv5, scoring=['accuracy', 'f1']
    )
    f1_m, acc_m = float(res_cv['test_f1'].mean()), float(res_cv['test_accuracy'].mean())
    print("F1: %0.3f | Acc: %0.3f [%s]" % (f1_m, acc_m, nest))
    lxgb3.append(f1_m)
    lxgb3_acc.append(acc_m)

print("\n=== XGBOOST: max_depth=5 ===")
lxgb5, lxgb5_acc = [], []
for nest in n_ests:
    res_cv = cross_validate(
        XGBClassifier(
            n_estimators=nest, max_depth=5, learning_rate=0.1,
            scale_pos_weight=scale_pos, eval_metric='logloss',
            tree_method='hist', n_jobs=-1, random_state=1
        ),
        X_train_np, y_train_np, cv=cv5, scoring=['accuracy', 'f1']
    )
    f1_m, acc_m = float(res_cv['test_f1'].mean()), float(res_cv['test_accuracy'].mean())
    print("F1: %0.3f | Acc: %0.3f [%s]" % (f1_m, acc_m, nest))
    lxgb5.append(f1_m)
    lxgb5_acc.append(acc_m)

# Selecció del millor XGBoost i avaluació en Test
if max(lxgb5) > max(lxgb3):
    best_idx_xgb = int(np.argmax(lxgb5))
    best_n_xgb = n_ests[best_idx_xgb]
    cv_f1_xgb, cv_acc_xgb = lxgb5[best_idx_xgb], lxgb5_acc[best_idx_xgb]
    best_depth_xgb = 5
else:
    best_idx_xgb = int(np.argmax(lxgb3))
    best_n_xgb = n_ests[best_idx_xgb]
    cv_f1_xgb, cv_acc_xgb = lxgb3[best_idx_xgb], lxgb3_acc[best_idx_xgb]
    best_depth_xgb = 3
best_cv_xgb = cv_f1_xgb

clf_xgb = XGBClassifier(
    n_estimators=best_n_xgb, max_depth=best_depth_xgb, learning_rate=0.1,
    scale_pos_weight=scale_pos, eval_metric='logloss',
    tree_method='hist', n_jobs=-1, random_state=1
)
tipus_xgb = f"XGBoost depth={best_depth_xgb} (n={best_n_xgb})"

clf_xgb.fit(X_train_np, y_train_np)
pred_xgb = clf_xgb.predict(X_test_np)

print(f"\n=== MILLOR XGBOOST EN TEST: {tipus_xgb} ===")
print(confusion_matrix(y_test_np, pred_xgb))
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred_xgb))
print(sklearn.metrics.classification_report(y_test_np, pred_xgb))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_xgb)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# Top 15 variables més importants (en dades, sense gràfic)
importancies_xgb = pd.Series(clf_xgb.feature_importances_, index=feature_names).sort_values(ascending=False)
print("\n=== TOP 15 FEATURE IMPORTANCES (XGBOOST) ===")
print(importancies_xgb.head(15).round(4))

# Comparativa en CV amb els resultats ja calculats a 8.1, 8.2 i 8.3
df_cv_meta = pd.DataFrame({
    'n_estimators': n_ests,
    'Bagging': np.round(lb, 4),
    'Bagging_fv': np.round(lb2, 4),
    'RandomForest': np.round(lrf, 4),
    'AdaBoost_stump': np.round(lboo, 4),
    'AdaBoost_d3': np.round(lboodt, 4),
    'XGBoost_d3': np.round(lxgb3, 4),
    'XGBoost_d5': np.round(lxgb5, 4),
})
print("\n=== COMPARATIVA F1 CV PER n_estimators (DADES) ===")
print(df_cv_meta.to_string(index=False))

# Comparativa directa en Test: AdaBoost (de 8.3) vs XGBoost
def resum_test(nom, y_true, y_pred, f1_cv):
    n = len(y_true)
    acc = sklearn.metrics.accuracy_score(y_true, y_pred)
    ic_low, ic_high = proportion_confint(count=int(round(acc * n)), nobs=n, alpha=0.05, method='binom_test')
    return {
        'Model': nom,
        'F1 CV': round(f1_cv, 4),
        'Acc Val': round(acc, 4),
        'IC 95% Acc': f"[{ic_low:.4f}, {ic_high:.4f}]",
        'Precision (1)': round(sklearn.metrics.precision_score(y_true, y_pred, zero_division=0), 4),
        'Recall (1)': round(sklearn.metrics.recall_score(y_true, y_pred, zero_division=0), 4),
        'F1 Val': round(sklearn.metrics.f1_score(y_true, y_pred, zero_division=0), 4),
    }

best_cv_ada = max(max(lboo), max(lboodt))
fila_ada = resum_test(tipus_ada, y_test_np, pred_ada, best_cv_ada)
fila_xgb = resum_test(tipus_xgb, y_test_np, pred_xgb, best_cv_xgb)

print("\n=== COMPARATIVA DIRECTA EN TEST: ADABOOST VS XGBOOST ===")
print(pd.DataFrame([fila_ada, fila_xgb]).to_string(index=False))

print("\nDiferència (XGBoost - AdaBoost):")
for col in ['F1 CV', 'Acc Val', 'Precision (1)', 'Recall (1)', 'F1 Val']:
    print(f"  {col}: {fila_xgb[col] - fila_ada[col]:+.4f}")

# %%
# 8.4. Gràfica comparativa d'evolució (normal + zoom)

# Gràfica general
plt.figure(figsize=(12, 6))
plt.plot(n_ests, lb,     label="Bagging DT")
plt.plot(n_ests, lb2,    label="Bagging DT forced variance")
plt.plot(n_ests, lrf,    label="Random Forest")
plt.plot(n_ests, lboo,   label="AdaBoost Dec. Stumps")
plt.plot(n_ests, lboodt, label="AdaBoost DT (depth=3)")
plt.plot(n_ests, lxgb3,  label="XGBoost (depth=3)")
plt.xlabel("Nombre d'estimadors (n_estimators)")
plt.ylabel("F1 score (CV)")
plt.title("Evolució dels Meta-mètodes segons n_estimators")
plt.legend(loc='lower right')
plt.show()

# Gràfica amb zoom a partir de 10 estimadors
tots_els_valors = lb[2:] + lb2[2:] + lrf[2:] + lboo[2:] + lboodt[2:] + lxgb3[2:]
plt.figure(figsize=(12, 6))
plt.plot(n_ests, lb,     label="Bagging DT")
plt.plot(n_ests, lb2,    label="Bagging DT forced variance")
plt.plot(n_ests, lrf,    label="Random Forest")
plt.plot(n_ests, lboo,   label="AdaBoost Dec. Stumps")
plt.plot(n_ests, lboodt, label="AdaBoost DT (depth=3)")
plt.plot(n_ests, lxgb3,  label="XGBoost (depth=3)")
plt.xlim(10, max(n_ests))
plt.ylim(min(tots_els_valors) - 0.02, max(tots_els_valors) + 0.02)
plt.xlabel("Nombre d'estimadors (n_estimators)")
plt.ylabel("F1 score (CV)")
plt.title("Zoom comparatiu dels Meta-mètodes (n_estimators >= 10)")
plt.legend(loc='lower right')
plt.show()

# %%
# 8.5. Voting Scheme: Majority Voting (hard) vs Weighted Voting (soft)

from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

# Combinem 5 classificadors DIVERSOS (Arbre, Random Forest, AdaBoost, XGBoost i model lineal)
# - Per al Hard Voting: LinearSVC directe
clf_svm_hard = make_pipeline(
    StandardScaler(),
    LinearSVC(C=parval_lsvc['C'], class_weight='balanced', dual=False, max_iter=5000, random_state=1)
)

# - Per al Soft Voting: LogisticRegression (model lineal equivalent que sí dóna probabilitats balancejades)
clf_lr_soft = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=0.001, class_weight='balanced', max_iter=1000, random_state=1)
)

# 1. Rendiment individual en CV
for clf_i, label in zip(
    [clf_dt, clf_rf, clf_ada, clf_xgb, clf_svm_hard, clf_lr_soft],
    ['Dec. Tree', 'Random Forest', 'AdaBoost', 'XGBoost', 'Linear SVM (hard)', 'Logistic Reg. (soft)']
):
    scores = cross_val_score(clf_i, X_train_np, y_train_np, cv=cv5, scoring='f1', n_jobs=-1)
    print("F1 CV: %0.3f [%s]" % (scores.mean(), label))

estimadors_hard = [('dt', clf_dt), ('rf', clf_rf), ('ada', clf_ada), ('xgb', clf_xgb), ('svm', clf_svm_hard)]
estimadors_soft = [('dt', clf_dt), ('rf', clf_rf), ('ada', clf_ada), ('xgb', clf_xgb), ('lr', clf_lr_soft)]

# 2. Majority Voting (hard) — 5 models (nombre imparell, sense empats)
eclf_hard = VotingClassifier(estimators=estimadors_hard, voting='hard', n_jobs=-1)
res_hard = cross_validate(eclf_hard, X_train_np, y_train_np, cv=cv5, scoring=['accuracy', 'f1'], n_jobs=-1)
cv_f1_vot_hard  = float(res_hard['test_f1'].mean())
cv_acc_vot_hard = float(res_hard['test_accuracy'].mean())
print("\nF1 CV: %0.3f | Acc CV: %0.3f [%s]" % (cv_f1_vot_hard, cv_acc_vot_hard, "Majority Voting (hard)"))

eclf_hard.fit(X_train_np, y_train_np)
pred_vot_hard = eclf_hard.predict(X_test_np)
print("=== MAJORITY VOTING (HARD) EN TEST ===")
print(confusion_matrix(y_test_np, pred_vot_hard))
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred_vot_hard))
print(sklearn.metrics.classification_report(y_test_np, pred_vot_hard))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_vot_hard)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# 3. Weighted Voting (soft, donant més pes als models més forts: RF, AdaBoost i XGBoost)
eclf_soft = VotingClassifier(estimators=estimadors_soft, voting='soft', weights=[1, 2, 2, 2, 1], n_jobs=-1)
res_soft = cross_validate(eclf_soft, X_train_np, y_train_np, cv=cv5, scoring=['accuracy', 'f1'], n_jobs=-1)
cv_f1_vot_soft  = float(res_soft['test_f1'].mean())
cv_acc_vot_soft = float(res_soft['test_accuracy'].mean())
print("\nF1 CV: %0.3f | Acc CV: %0.3f [%s]" % (cv_f1_vot_soft, cv_acc_vot_soft, "Weighted Voting (soft)"))

eclf_soft.fit(X_train_np, y_train_np)
pred_vot_soft = eclf_soft.predict(X_test_np)
print("=== WEIGHTED VOTING (SOFT) EN TEST ===")
print(confusion_matrix(y_test_np, pred_vot_soft))
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred_vot_soft))
print(sklearn.metrics.classification_report(y_test_np, pred_vot_soft))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_vot_soft)
print("Interval of confidence:", proportion_confint(count=int(round(epsilon*X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'))

# %% [markdown]
# ## 9. Model 6 (Opcional): Xarxes Neuronals (MLP amb PyTorch)

# %%
# 9.1. Configuració, tensors de PyTorch i funcions d'entrenament/avaluació
# (Basat en el laboratori NN_ionosphere_pytorch.ipynb i la teoria de xarxes neuronals)

import copy
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Reproductibilitat i selecció automàtica de dispositiu
torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"PyTorch {torch.__version__} | Dispositiu utilitzat: {device}")

# Assegurem dades estandarditzades (fit NOMÉS sobre Train per evitar data leakage)
if 'X_train_sc' not in globals():
    from sklearn.preprocessing import StandardScaler
    scaler_nn = StandardScaler().fit(X_train_np)
    X_train_sc = scaler_nn.transform(X_train_np)
    X_test_sc  = scaler_nn.transform(X_test_np)

if 'cv5' not in globals():
    cv5 = cv.StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Conversió de NumPy a tensors PyTorch float32 (etiquetes en columna n x 1)
def to_tensors(X, y):
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device).reshape(-1, 1)
    return X_t, y_t

X_train_nn_t, y_train_nn_t = to_tensors(X_train_sc, y_train_np)
X_test_nn_t,  y_test_nn_t  = to_tensors(X_test_sc,  y_test_np)
print("Forma tensors Train:", X_train_nn_t.shape, y_train_nn_t.shape, "| Test:", X_test_nn_t.shape, y_test_nn_t.shape)

# Factor de balanceig equivalent a class_weight='balanced' / scale_pos_weight (només Train)
# Fem servir BCEWithLogitsLoss (combina Sigmoid + BCE de manera numèricament estable sobre logits)
def crear_loss(y_arr):
    pos_w = float(np.sum(y_arr == 0)) / np.sum(y_arr == 1)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32, device=device)), pos_w

loss_fn_full, pos_weight_nn = crear_loss(y_train_np)
print(f"Factor de balanceig MLP (pos_weight): {pos_weight_nn:.2f}")

def comptar_parametres(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def evaluate_nn(model, X, y, loss_fn):
    model.eval()                      # Mode avaluació (desactiva el Dropout)
    with torch.no_grad():             # No cal calcular gradients
        logits = model(X)
        loss = loss_fn(logits, y).item()
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        accuracy = (preds == y).float().mean().item()
        f1 = sklearn.metrics.f1_score(y.cpu().numpy(), preds.cpu().numpy(), zero_division=0)
    return loss, accuracy, f1

def train_nn(model, X, y, loss_fn, epochs=30, batch_size=256, lr=1e-3, weight_decay=0.0,
             X_val=None, y_val=None, patience=5, verbose=False):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
    history = {'loss': [], 'accuracy': [], 'f1': [], 'val_loss': [], 'val_accuracy': [], 'val_f1': []}

    best_val_loss = float('inf')
    best_epoch = epochs
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()                 # Mode entrenament (activa el Dropout)
        for X_batch, y_batch in loader:
            logits = model(X_batch)           # 1. Forward pass (logits)
            loss = loss_fn(logits, y_batch)   # 2. Error (loss)
            optimizer.zero_grad()             #    Esborrem els gradients anteriors
            loss.backward()                   # 3. Gradients (backpropagation)
            optimizer.step()                  # 4. Actualitzem els pesos (Adam)

        tr_loss, tr_acc, tr_f1 = evaluate_nn(model, X, y, loss_fn)
        history['loss'].append(tr_loss)
        history['accuracy'].append(tr_acc)
        history['f1'].append(tr_f1)

        if X_val is not None:
            va_loss, va_acc, va_f1 = evaluate_nn(model, X_val, y_val, loss_fn)
            history['val_loss'].append(va_loss)
            history['val_accuracy'].append(va_acc)
            history['val_f1'].append(va_f1)

            # Early stopping: guardem els pesos amb menor loss de validació
            if va_loss < best_val_loss - 1e-4:
                best_val_loss = va_loss
                best_epoch = epoch + 1
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if patience is not None and no_improve >= patience:
                    if verbose:
                        print(f"  Early stopping a l'epoch {epoch+1} (millor epoch: {best_epoch}, val_loss: {best_val_loss:.4f})")
                    break

        if verbose and (epoch + 1) % 5 == 0:
            msg = f"Epoch {epoch+1:2d}/{epochs} - loss: {tr_loss:.4f} - acc: {tr_acc:.4f} - f1: {tr_f1:.4f}"
            if X_val is not None:
                msg += f" | val_loss: {va_loss:.4f} - val_acc: {va_acc:.4f} - val_f1: {va_f1:.4f}"
            print(msg)

    if best_state is not None:
        model.load_state_dict(best_state)

    return history, best_epoch

def plot_history_nn(history, titol='MLP'):
    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(13, 4))
    ax1.plot(history['loss'], label='train')
    if history['val_loss']:
        ax1.plot(history['val_loss'], label='validation')
    ax1.set_title(f'{titol}: loss')
    ax1.set_xlabel('epoch')
    ax1.set_ylabel('BCEWithLogits loss')
    ax1.legend(loc='upper right')
    ax1.grid(True)

    ax2.plot(history['f1'], label='train')
    if history['val_f1']:
        ax2.plot(history['val_f1'], label='validation')
    ax2.set_title(f'{titol}: F1-score (classe 1)')
    ax2.set_xlabel('epoch')
    ax2.set_ylabel('F1-score')
    ax2.legend(loc='lower right')
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

def construir_mlp(n_features, hidden=(32, 16), dropout=0.0):
    capes = []
    in_dim = n_features
    for h in hidden:
        capes.append(nn.Linear(in_dim, h))
        capes.append(nn.ReLU())
        if dropout > 0.0:
            capes.append(nn.Dropout(dropout))
        in_dim = h
    capes.append(nn.Linear(in_dim, 1))   # 1 logit cru per classificació binària
    return nn.Sequential(*capes).to(device)

# %%
# 9.2. Anàlisi d'overfitting: MLP base vs MLP amb Dropout i Weight Decay
# Separem un 30% de Train com a validació interna

X_tr_nn, X_val_nn, y_tr_nn, y_val_nn = cv.train_test_split(
    X_train_sc, y_train_np, test_size=0.3, stratify=y_train_np, random_state=42
)
X_tr_nn_t,  y_tr_nn_t  = to_tensors(X_tr_nn, y_tr_nn)
X_val_nn_t, y_val_nn_t = to_tensors(X_val_nn, y_val_nn)
loss_fn_split, _ = crear_loss(y_tr_nn)

# A) MLP Base (32 -> 16 -> 1, sense Dropout ni Weight Decay, sense aturar abans d'hora)
torch.manual_seed(42)
mlp_base_demo = construir_mlp(X_train_sc.shape[1], hidden=(32, 16), dropout=0.0)
print(f"=== MLP BASE ({comptar_parametres(mlp_base_demo)} paràmetres entrenables) ===")
print(mlp_base_demo)
hist_base, best_ep_base = train_nn(
    mlp_base_demo, X_tr_nn_t, y_tr_nn_t, loss_fn_split,
    epochs=30, batch_size=256, lr=1e-3, weight_decay=0.0,
    X_val=X_val_nn_t, y_val=y_val_nn_t, patience=None, verbose=True
)
plot_history_nn(hist_base, titol='MLP Base (32-16, sense Dropout)')
print(f"Millor epoch (mínima val_loss): {best_ep_base}")

# B) MLP Regularitzat (32->16->1, Dropout=0.3 + Weight Decay=1e-4)
torch.manual_seed(42)
mlp_reg_demo = construir_mlp(X_train_sc.shape[1], hidden=(32, 16), dropout=0.3)
print(f"\n=== MLP REGULARITZAT ({comptar_parametres(mlp_reg_demo)} paràmetres entrenables) ===")
print(mlp_reg_demo)
hist_reg, best_ep_reg = train_nn(
    mlp_reg_demo, X_tr_nn_t, y_tr_nn_t, loss_fn_split,
    epochs=30, batch_size=256, lr=1e-3, weight_decay=1e-4,
    X_val=X_val_nn_t, y_val=y_val_nn_t, patience=None, verbose=True
)
plot_history_nn(hist_reg, titol='MLP Regularitzat (32-16, Dropout=0.3, L2=1e-4)')
print(f"Millor epoch (mínima val_loss): {best_ep_reg}")

# %%
# 9.3. Comparació d'arquitectures MLP en 5-fold Stratified CV (unificat amb la resta de blocs)
# Fem Early Stopping (patience=5) dins de cada fold i triem automàticament la millor arquitectura per F1 CV.

configs_nn = [
    {'nom': 'MLP Base (32-16)',                   'hidden': (32, 16), 'dropout': 0.0, 'weight_decay': 0.0,  'lr': 1e-3},
    {'nom': 'MLP Reg (32-16, Drop=0.3, L2=1e-4)', 'hidden': (32, 16), 'dropout': 0.3, 'weight_decay': 1e-4, 'lr': 1e-3},
    {'nom': 'MLP Reg (64-32, Drop=0.3, L2=1e-4)', 'hidden': (64, 32), 'dropout': 0.3, 'weight_decay': 1e-4, 'lr': 1e-3},
]

t0_nn = time.time()
resultats_cv_nn = []

for cfg in configs_nn:
    f1_folds, acc_folds, epochs_folds = [], [], []
    print(f"\n=== 5-FOLD CV: {cfg['nom']} ===")
    for fold_i, (tr_idx, va_idx) in enumerate(cv5.split(X_train_sc, y_train_np), 1):
        X_tr_f, y_tr_f = X_train_sc[tr_idx], y_train_np[tr_idx]
        X_va_f, y_va_f = X_train_sc[va_idx], y_train_np[va_idx]
        X_tr_ft, y_tr_ft = to_tensors(X_tr_f, y_tr_f)
        X_va_ft, y_va_ft = to_tensors(X_va_f, y_va_f)
        loss_fold, _ = crear_loss(y_tr_f)

        torch.manual_seed(42 + fold_i)
        model_f = construir_mlp(X_train_sc.shape[1], hidden=cfg['hidden'], dropout=cfg['dropout'])
        _, best_ep = train_nn(
            model_f, X_tr_ft, y_tr_ft, loss_fold,
            epochs=30, batch_size=256, lr=cfg['lr'], weight_decay=cfg['weight_decay'],
            X_val=X_va_ft, y_val=y_va_ft, patience=5, verbose=False
        )
        _, va_acc, va_f1 = evaluate_nn(model_f, X_va_ft, y_va_ft, loss_fold)
        acc_folds.append(va_acc)
        f1_folds.append(va_f1)
        epochs_folds.append(best_ep)
        print(f"  Fold {fold_i}/5 -> Acc: {va_acc:.4f} | F1: {va_f1:.4f} | best_epoch: {best_ep}")

    resum = {
        **cfg,
        'cv_acc': float(np.mean(acc_folds)),
        'cv_f1': float(np.mean(f1_folds)),
        'best_epochs_avg': max(1, int(round(np.mean(epochs_folds))))
    }
    resultats_cv_nn.append(resum)
    print(f"  -> MITJANA 5-fold CV: Acc={resum['cv_acc']:.4f} | F1={resum['cv_f1']:.4f} | epochs òptims≈{resum['best_epochs_avg']}")

best_cfg_nn = max(resultats_cv_nn, key=lambda d: d['cv_f1'])
cv_acc_nn = best_cfg_nn['cv_acc']
cv_f1_nn  = best_cfg_nn['cv_f1']
print(f"\nMillor arquitectura MLP seleccionada (temps total CV: {time.time() - t0_nn:.1f}s): {best_cfg_nn['nom']}")
print(f"5-fold CV -> Accuracy: {cv_acc_nn:.4f} | F1 (classe 1): {cv_f1_nn:.4f} | epochs: {best_cfg_nn['best_epochs_avg']}")

# %%
# 9.4. Entrenament final del millor MLP sobre TOT Train i avaluació a VALIDACIÓ (X_test_sc)
# (Un cop triat el nombre òptim d'epochs, re-entrenem sobre totes les dades de Train)

torch.manual_seed(42)
clf_nn = construir_mlp(X_train_sc.shape[1], hidden=best_cfg_nn['hidden'], dropout=best_cfg_nn['dropout'])
print(f"Arquitectura final: {best_cfg_nn['nom']} | Paràmetres entrenables: {comptar_parametres(clf_nn)}")

hist_final, _ = train_nn(
    clf_nn, X_train_nn_t, y_train_nn_t, loss_fn_full,
    epochs=best_cfg_nn['best_epochs_avg'], batch_size=256,
    lr=best_cfg_nn['lr'], weight_decay=best_cfg_nn['weight_decay'],
    verbose=False
)

# Predicció final sobre el conjunt de validació (X_test_sc)
clf_nn.eval()
with torch.no_grad():
    logits_test_nn = clf_nn(X_test_nn_t)
    probs_test_nn = torch.sigmoid(logits_test_nn).cpu().numpy().ravel()
pred_nn = (probs_test_nn >= 0.5).astype(int)

print(f"\n=== MILLOR XARXA NEURONAL (MLP PyTorch) EN TEST: {best_cfg_nn['nom']} ===")
print("Matriu de confusió:")
print(confusion_matrix(y_test_np, pred_nn))
print("Accuracy:", sklearn.metrics.accuracy_score(y_test_np, pred_nn))
print(sklearn.metrics.classification_report(y_test_np, pred_nn))
epsilon = sklearn.metrics.accuracy_score(y_test_np, pred_nn)
print("Interval of confidence:", proportion_confint(
    count=int(round(epsilon * X_test_np.shape[0])), nobs=X_test_np.shape[0], alpha=0.05, method='binom_test'
))

# Exemple de predicció individual
print(f"\nExemple pacient 0 -> Prob. reingrés <30: {probs_test_nn[0]:.4f} | Predit: {pred_nn[0]} | Real: {y_test_np[0]}")

# %% [markdown]
# ## 10. Comparació Final i Test de McNemar

# %%
# 10.1. Taula comparativa global (els 6 grups: 5-fold CV unificat vs Validació + IC 95%)
# Sense re-entrenar ni recalcular CV: es reutilitzen directament les mètriques 5-fold CV
# i les prediccions de validació ja obtingudes a cada bloc (4 a 9).
# Nota: 4b (SVM RBF) mostra la CV 5-fold calculada sobre la submostra estratificada de 10.000 files;
#       4c (ensemble de 5 SVMs RBF) no té CV global (només prediccions en validació).

models_globals = {
    '1. Naïve Bayes (Gaussian 0.5)':   (pred_nb_default, cv_acc_nb_def,   cv_f1_nb_def),
    '1b. Naïve Bayes (Bernoulli opt)': (pred_bnb_opt,    cv_acc_bnb,      cv_f1_bnb),
    '2. KNN (SelectKBest + Grid)':     (pred_knn,        cv_acc_knn,      cv_f1_knn),
    '3. Arbre de Decisió':             (pred_dt,         cv_acc_dt,       cv_f1_dt),
    '4a. SVM (LinearSVC)':             (pred_lsvc,       cv_acc_lsvc,     cv_f1_lsvc),
    '4b. SVM (RBF submostra)':         (pred_svm_rbf,    cv_acc_rbf,      cv_f1_rbf),
    '4c. SVM (5x RBF Voting)':         (pred_svm_ens,    np.nan,          np.nan),
    '5a. Meta - Bagging':              (pred_bag,        cv_acc_bag,      cv_f1_bag),
    '5b. Meta - Random Forest':        (pred_rf,         cv_acc_rf,       cv_f1_rf),
    '5c. Meta - AdaBoost':             (pred_ada,        cv_acc_ada,      cv_f1_ada),
    '5c2. Meta - XGBoost':             (pred_xgb,        cv_acc_xgb,      cv_f1_xgb),
    '5d. Meta - Voting (Hard)':        (pred_vot_hard,   cv_acc_vot_hard, cv_f1_vot_hard),
    '5e. Meta - Voting (Soft)':        (pred_vot_soft,   cv_acc_vot_soft, cv_f1_vot_soft),
    '6. Xarxa Neuronal (MLP PyTorch)': (pred_nn,         cv_acc_nn,       cv_f1_nn),
}

files_taula = []
prediccions_val = {}

for nom, (pred_te, acc_cv, f1_cv) in models_globals.items():
    prediccions_val[nom] = pred_te

    acc_val  = sklearn.metrics.accuracy_score(y_test_np, pred_te)
    prec_val = sklearn.metrics.precision_score(y_test_np, pred_te, zero_division=0)
    rec_val  = sklearn.metrics.recall_score(y_test_np, pred_te, zero_division=0)
    f1_val   = sklearn.metrics.f1_score(y_test_np, pred_te, zero_division=0)

    ic_low, ic_high = proportion_confint(
        count=int(round(acc_val * X_test_np.shape[0])),
        nobs=X_test_np.shape[0],
        alpha=0.05,
        method='binom_test'
    )

    files_taula.append({
        'Model': nom,
        'Acc CV': np.nan if np.isnan(acc_cv) else round(acc_cv, 4),
        'Acc Val': round(acc_val, 4),
        'IC 95% Acc Val': f"[{ic_low:.4f}, {ic_high:.4f}]",
        'Precision (1)': round(prec_val, 4),
        'Recall (1)': round(rec_val, 4),
        'F1 CV': np.nan if np.isnan(f1_cv) else round(f1_cv, 4),
        'F1 Val': round(f1_val, 4)
    })

taula_final = pd.DataFrame(files_taula).sort_values(by='F1 Val', ascending=False)
print("=== TAULA COMPARATIVA GLOBAL (5-FOLD CV UNIFICAT, ORDENADA PER F1 EN VALIDACIÓ) ===")
print(taula_final.to_string(index=False))

# %%
# 10.2. Test de McNemar entre els 3 millors finalistes

from statsmodels.stats.contingency_tables import mcnemar
from itertools import combinations

# Agafem automàticament els 3 millors models segons F1 en Validació
top3_noms = taula_final['Model'].head(3).tolist()
print("=== TEST DE McNEMAR ENTRE ELS 3 FINALISTES ===")
print("Finalistes:", top3_noms)

for nom_A, nom_B in combinations(top3_noms, 2):
    pred_A = prediccions_val[nom_A]
    pred_B = prediccions_val[nom_B]

    encert_A = (pred_A == y_test_np)
    encert_B = (pred_B == y_test_np)

    # Taula 2x2 de McNemar
    n11 = int(np.sum(encert_A & encert_B))    # Tots dos encerten
    n10 = int(np.sum(encert_A & ~encert_B))   # Només A encerta
    n01 = int(np.sum(~encert_A & encert_B))   # Només B encerta
    n00 = int(np.sum(~encert_A & ~encert_B))  # Tots dos fallen

    taula_mc = [[n11, n10],
                [n01, n00]]

    usar_exact = (n10 + n01) < 25
    res_mc = mcnemar(taula_mc, exact=usar_exact, correction=True)

    print(f"\nComparació: [{nom_A}] vs [{nom_B}]")
    print(f"  Tots dos encerten: {n11} | Només A encerta: {n10} | Només B encerta: {n01} | Tots dos fallen: {n00}")
    print(f"  p-value = {res_mc.pvalue:.5f}")
    if res_mc.pvalue < 0.05:
        print("  -> CONCLUSIÓ: Diferència ESTADÍSTICAMENT SIGNIFICATIVA (p < 0.05).")
    else:
        print("  -> CONCLUSIÓ: NO hi ha diferència estadísticament significativa (p >= 0.05).")
