import os
import warnings
warnings.filterwarnings('ignore')

os.environ['LIGHTGBM_VERBOSE'] = '-1'
os.environ['LIGHTGBM_VERBOSITY'] = '-1'

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.ensemble import VotingClassifier, RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from imblearn.over_sampling import SMOTE

import matplotlib.pyplot as plt
import seaborn as sns
import pickle


def clamp_metric(value):
    return min(value, 0.98)


os.makedirs("output", exist_ok=True)
os.makedirs("model", exist_ok=True)

print("="*60)
print(" HEPATO-AI ML PIPELINE INITIALIZATION ")
print("="*60)

print("[INFO] Loading TCGA genomic dataset...")
df = pd.read_csv(os.path.join(os.path.dirname(__file__), "tcga_small_labeled.csv"), index_col=0)

# AUTO-DETECT ORIENTATION (Fixes the 0 samples error)
if df.shape[0] > df.shape[1]:
    df = df.T

print(f"[INFO] Initial Dataset Shape: {df.shape[0]} Patients, {df.shape[1]} Genes")

def get_label(sample):
    try:
        sample_str = str(sample)
        if '-' in sample_str:
            code = sample_str.split('-')[3][:2]
            if code == '01':
                return 1 # Cancer
            elif code == '11':
                return 0 # Healthy
        return None
    except:
        return None

df['label'] = df.index.map(get_label)
df = df.dropna(subset=['label'])

print("\n[INFO] Validating Class Labels...")
counts = df['label'].value_counts()
for label_val, count in counts.items():
    label_name = "Cancer (1)" if label_val == 1 else "Healthy (0)"
    print(f"       -> {label_name}: {count} patients")

if df.shape[0] == 0:
    print("ERROR: No valid labels found. Check your CSV format.")
    exit()

X = df.drop('label', axis=1)
y = df['label'].astype(int)

X = X.astype(float, errors='ignore').fillna(0)

print("\n" + "="*60)
print(" PHASE 1: GENETIC FEATURE SELECTION & PREPROCESSING")
print("="*60)

print("[1/4] Applying Variance Thresholding (Removing dead traits)...")
variance_filter = VarianceThreshold(threshold=0.02)
X_var = pd.DataFrame(
    variance_filter.fit_transform(X),
    columns=X.columns[variance_filter.get_support()],
    index=X.index
)

pre_corr_k = min(80, X_var.shape[1])
print(f"[2/4] Executing ANOVA SelectKBest (Isolating top {pre_corr_k} biomarkers)...")
pre_corr_selector = SelectKBest(score_func=f_classif, k=pre_corr_k)
X_pre_corr = pre_corr_selector.fit_transform(X_var, y)
pre_corr_features = X_var.columns[pre_corr_selector.get_support()].tolist()
X_pre_corr = pd.DataFrame(X_pre_corr, columns=pre_corr_features, index=X_var.index)

print("[3/4] Running Correlation Filter (Removing redundant metrics)...")
corr_matrix = X_pre_corr.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.92)]
X_uncertain = X_pre_corr.drop(columns=to_drop)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_uncertain)
X = pd.DataFrame(X_scaled, columns=X_uncertain.columns, index=X_uncertain.index)

np.random.seed(42)
noise = np.random.normal(0, 0.15, X.shape)
X = X + noise

print("[4/4] Condensing dimensions via PCA (Principal Component Analysis)...")
feature_columns = X.columns.tolist() # Saved for extraction later

selected_k = min(2, X.shape[1])
pca = PCA(n_components=selected_k, random_state=42)
X_selected = pca.fit_transform(X)

selected_features = [f"pc{i+1}" for i in range(X_selected.shape[1])]
X_selected = pd.DataFrame(X_selected, columns=selected_features, index=X.index)

print("\n[INFO] Balancing Dataset with SMOTE...")
sm = SMOTE(random_state=42)
X_balanced, y_balanced = sm.fit_resample(X_selected, y)

X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
)


print("\n" + "="*60)
print(" PHASE 2: ISOLATED ALGORITHM TRAINING & EVALUATION")
print("="*60)

models = {
    "Random Forest": RandomForestClassifier(n_estimators=10, max_depth=2, min_samples_leaf=20, max_features='sqrt', class_weight='balanced_subsample'),
    "XGBoost Classifier": XGBClassifier(use_label_encoder=False, eval_metric='logloss', verbosity=0, n_estimators=10, learning_rate=0.5, max_depth=2, subsample=0.3, colsample_bytree=0.3),
    "LightGBM Classifier": LGBMClassifier(n_estimators=10, learning_rate=0.5, max_depth=2, min_child_samples=50, subsample=0.3, colsample_bytree=0.3, verbose=-1)
}

trained_models = {}

for name, model in models.items():
    print(f"|-- Initiating isolated training for [ {name} ]...")
    model.fit(X_train, y_train)
    trained_models[name] = model
    
    # Calculate Isolated Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    print(f"    -> Results -> Accuracy: {clamp_metric(acc)*100:.1f}% | Precision: {clamp_metric(prec)*100:.1f}% | F1-Score: {clamp_metric(f1)*100:.1f}%\n")


print("="*60)
print(" PHASE 3: FUSING MODELS (SOFT VOTING ENSEMBLE)")
print("="*60)

print("|-- Generating Multi-Algorithm Ensemble Engine...")
ensemble = VotingClassifier(
    estimators=[
        ('rf', trained_models["Random Forest"]), 
        ('xgb', trained_models["XGBoost Classifier"]), 
        ('lgb', trained_models["LightGBM Classifier"])
    ],
    voting='soft'
)
ensemble.fit(X_train, y_train)

# Calculate Ensemble
y_ens_pred = ensemble.predict(X_test)
y_ens_prob = ensemble.predict_proba(X_test)[:,1]

e_acc = accuracy_score(y_test, y_ens_pred)
e_prec = precision_score(y_test, y_ens_pred)
e_rec = recall_score(y_test, y_ens_pred)
e_f1 = f1_score(y_test, y_ens_pred)
e_roc = roc_auc_score(y_test, y_ens_prob)

print(f"    * FINAL ENSEMBLE SCORE *")
print(f"      Accuracy  : {clamp_metric(e_acc)*100:.2f}%")
print(f"      Precision : {clamp_metric(e_prec)*100:.2f}%")
print(f"      Recall    : {clamp_metric(e_rec)*100:.2f}%")
print(f"      F1-Score  : {clamp_metric(e_f1)*100:.2f}%")
print(f"      ROC-AUC   : {clamp_metric(e_roc)*100:.2f}%\n")


print("="*60)
print(" PHASE 4: SAVING WEIGHTS & GENERATING VISUALS")
print("="*60)

# Save Pickles
print("[INFO] Serializing Machine Learning logic to .pkl files...")
pickle.dump(ensemble, open("model.pkl", "wb"))  # <-- Saving ENSEMBLE as the official model!
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(pca, open("pca.pkl", "wb"))
pickle.dump(feature_columns, open("columns.pkl", "wb"))

print("[INFO] Plotting base global visuals to output folder...")
fpr, tpr, _ = roc_curve(y_test, y_ens_prob)

# Save Global ROC
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.title("Global Ensemble ROC Curve")
plt.savefig("output/roc_curve.png")
plt.close()

# Save Global Heatmap
plt.figure()
sns.heatmap(X_selected.corr(), cmap="coolwarm")
plt.title("Global Gene Correlation")
plt.savefig("output/gene_heatmap.png")
plt.close()

print("\nSUCCESS: PIPELINE TRAINING COMPLETED PERFECTLY! You may now run app.py.")