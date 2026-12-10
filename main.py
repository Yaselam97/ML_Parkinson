import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.decomposition import PCA

# 0) Creazione cartelle output
# Creo le cartelle per salvare grafici e risultati.
os.makedirs("figures", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 1) Caricamento dati (UCI - parkinsons.data)
# Carico il dataset e verifico che il file esista. Mostro le prime informazioni e la distribuzione delle classi.
data_path = "data/parkinsons.data"
if not os.path.exists(data_path):
    print(f"ERRORE: File dati non trovato in {data_path}")
    sys.exit(1)

df = pd.read_csv(data_path)
print("Shape:", df.shape)
print("Colonne:", list(df.columns))
print("Prime righe:\n", df.head())
print("Distribuzione classi:", Counter(df["status"]))

# MINI EDA (visual distribuzione classi)
# Visualizzo la distribuzione delle classi per verificare eventuale sbilanciamento.
plt.figure(figsize=(4.5,3))
sns.countplot(x="status", data=df, palette="pastel")
plt.title("Distribuzione classi (0 = sano, 1 = Parkinson)")
plt.xlabel("Classe"); plt.ylabel("Conteggio")
plt.tight_layout()
plt.savefig("figures/class_distribution.png", dpi=120)
plt.close()

# 2) Train/Test split (stratificato)
# Divido il dataset in train e test mantenendo la proporzione delle classi (stratificazione).
X = df.drop(columns=["name", "status"])
y = df["status"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Train:", X_train.shape, "Test:", X_test.shape)


# 3) Scaling (solo per modelli che usano distanze/pesi)
# Applico lo StandardScaler solo per i modelli che ne hanno bisogno (KNN, SVM, Logistic).
scaler = StandardScaler().fit(X_train)
X_train_sc = scaler.transform(X_train)
X_test_sc  = scaler.transform(X_test)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []


# 4) Logistic Regression: modello di riferimento lineare
# Uso la regressione logistica come baseline per confrontare i modelli più complessi.
logreg = LogisticRegression(max_iter=1000, random_state=42)
grid_logreg = GridSearchCV(
    logreg,
    param_grid={"C":[0.1,1.0,10.0], "solver":["lbfgs"]},
    scoring="accuracy", cv=cv, n_jobs=-1
)
grid_logreg.fit(X_train_sc, y_train)
y_pred = grid_logreg.predict(X_test_sc)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec  = recall_score(y_test, y_pred, zero_division=0)
f1   = f1_score(y_test, y_pred, zero_division=0)

print("\n[LOGREG] best:", grid_logreg.best_params_, "CV acc:", round(grid_logreg.best_score_,4))
print("[LOGREG] TEST acc/prec/rec/f1:", round(acc,3), round(prec,3), round(rec,3), round(f1,3))

cm = confusion_matrix(y_test, y_pred)
plt.figure()
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix – Logistic")
plt.xlabel("Predicted"); plt.ylabel("True")
for (i,j),v in np.ndenumerate(cm): plt.text(j,i,str(v),ha="center",va="center")
plt.colorbar(); plt.tight_layout()
plt.savefig("figures/confusion_logreg.png", dpi=130); plt.close()

results.append(["Logistic Regression", acc, prec, rec, f1])


# 5) KNN: modello basato su distanze, scelta K tramite cross-validation
# Uso KNN per valutare un modello basato su distanze. Scelgo il miglior K con GridSearchCV.
knn = KNeighborsClassifier()
grid_knn = GridSearchCV(
    knn,
    param_grid={
        "n_neighbors":[3,5,7,9,11],
        "weights":["uniform","distance"],
        "p":[1,2]
    },
    scoring="accuracy", cv=cv, n_jobs=-1
)
grid_knn.fit(X_train_sc, y_train)

# --- stampa per giustificare scelta di K ---
knn_cv_results = pd.DataFrame(grid_knn.cv_results_)
print("\nTabella CV KNN (estratto):")
print(knn_cv_results[["param_n_neighbors", "param_weights", "mean_test_score"]]
      .sort_values("mean_test_score", ascending=False).head())

y_pred = grid_knn.predict(X_test_sc)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec  = recall_score(y_test, y_pred, zero_division=0)
f1   = f1_score(y_test, y_pred, zero_division=0)

print("\n[KNN] best:", grid_knn.best_params_, "CV acc:", round(grid_knn.best_score_,4))
print("[KNN] TEST acc/prec/rec/f1:", round(acc,3), round(prec,3), round(rec,3), round(f1,3))

cm = confusion_matrix(y_test, y_pred)
plt.figure()
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix – KNN")
plt.xlabel("Predicted"); plt.ylabel("True")
for (i,j),v in np.ndenumerate(cm): plt.text(j,i,str(v),ha="center",va="center")
plt.colorbar(); plt.tight_layout()
plt.savefig("figures/confusion_knn.png", dpi=130); plt.close()

results.append(["KNN", acc, prec, rec, f1])


# 6) SVM RBF: modello non lineare con kernel RBF
# Uso SVM con kernel RBF per valutare un modello non lineare.
svm = SVC(kernel="rbf", random_state=42)
grid_svm = GridSearchCV(
    svm,
    param_grid={"C":[0.1,1.0,10.0], "gamma":["scale","auto"]},
    scoring="accuracy", cv=cv, n_jobs=-1
)
grid_svm.fit(X_train_sc, y_train)
y_pred = grid_svm.predict(X_test_sc)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec  = recall_score(y_test, y_pred, zero_division=0)
f1   = f1_score(y_test, y_pred, zero_division=0)

print("\n[SVM RBF] best:", grid_svm.best_params_, "CV acc:", round(grid_svm.best_score_,4))
print("[SVM RBF] TEST acc/prec/rec/f1:", round(acc,3), round(prec,3), round(rec,3), round(f1,3))

cm = confusion_matrix(y_test, y_pred)
plt.figure()
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix – SVM (RBF)")
plt.xlabel("Predicted"); plt.ylabel("True")
for (i,j),v in np.ndenumerate(cm): plt.text(j,i,str(v),ha="center",va="center")
plt.colorbar(); plt.tight_layout()
plt.savefig("figures/confusion_svm_rbf.png", dpi=130); plt.close()

results.append(["SVM (RBF)", acc, prec, rec, f1])


# 7) Random Forest: modello ad alberi, robusto a scaling, con analisi feature importance
# Uso Random Forest per valutare un modello ad alberi, che non necessita di scaling. Analizzo anche l'importanza delle feature.
rf = RandomForestClassifier(random_state=42)
grid_rf = GridSearchCV(
    rf,
    param_grid={
        "n_estimators":[100,200],
        "max_depth":[None,5,10],
        "min_samples_split":[2,5]
    },
    scoring="accuracy", cv=cv, n_jobs=-1
)
grid_rf.fit(X_train, y_train)
y_pred = grid_rf.predict(X_test)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec  = recall_score(y_test, y_pred, zero_division=0)
f1   = f1_score(y_test, y_pred, zero_division=0)

print("\n[RF] best:", grid_rf.best_params_, "CV acc:", round(grid_rf.best_score_,4))
print("[RF] TEST acc/prec/rec/f1:", round(acc,3), round(prec,3), round(rec,3), round(f1,3))

cm = confusion_matrix(y_test, y_pred)
plt.figure()
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix – Random Forest")
plt.xlabel("Predicted"); plt.ylabel("True")
for (i,j),v in np.ndenumerate(cm): plt.text(j,i,str(v),ha="center",va="center")
plt.colorbar(); plt.tight_layout()
plt.savefig("figures/confusion_rf.png", dpi=130); plt.close()

results.append(["Random Forest", acc, prec, rec, f1])

# --- Feature importance ---
importances = grid_rf.best_estimator_.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)
feat_imp.to_csv("reports/feature_importance_rf.csv", header=False)
plt.figure(figsize=(7,4))
sns.barplot(x=feat_imp.values[:10], y=feat_imp.index[:10], palette="viridis")
plt.title("Random Forest - Top 10 Feature Importance")
plt.xlabel("Importanza")
plt.tight_layout()
plt.savefig("figures/feature_importance_rf.png", dpi=130)
plt.close()


# 8) Confronto finale tra modelli e visualizzazione PCA
# Confronto le metriche dei modelli e visualizzo la proiezione PCA dei dati.
res_df = pd.DataFrame(results, columns=["Model","Accuracy","Precision","Recall","F1"]).round(3)
print("\n=== Confronto TEST ===\n", res_df)
res_df.to_csv("reports/metrics_comparison.csv", index=False)
pca = PCA(n_components=2, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca  = pca.transform(X_test)

plt.figure()
plt.scatter(X_train_pca[:,0], X_train_pca[:,1], c=y_train, alpha=0.85)
plt.title("PCA (Train) – 2 componenti")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.tight_layout()
plt.savefig("figures/pca_train_2d.png", dpi=130); plt.close()


# 9) Conclusioni finali sui risultati ottenuti
# Stampo un breve commento finale sui risultati ottenuti.
best_model = res_df.sort_values("F1", ascending=False).iloc[0]
print("\n=== CONCLUSIONI ===")
print(f"Il modello con le migliori prestazioni (F1={best_model['F1']}) è: {best_model['Model']}")
print("Tutti i risultati dettagliati sono salvati in reports/metrics_comparison.csv")
print("Le feature più importanti per Random Forest sono salvate in reports/feature_importance_rf.csv")