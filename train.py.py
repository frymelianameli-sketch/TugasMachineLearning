# %% 1. Import library
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

# %% 2. Dataset Kaggle: Mushroom Classification (uciml)
# https://www.kaggle.com/datasets/uciml/mushroom-classification
FILE = "mushrooms.csv"
if os.path.exists(FILE):
    path = FILE
else:  # unduh otomatis dari Kaggle
    import kagglehub
    path = os.path.join(kagglehub.dataset_download("uciml/mushroom-classification"), FILE)
df = pd.read_csv(path)
X = df.drop(columns="class")  # semua fitur berupa kategori (kode huruf)
y = (df["class"] == "p").astype(int)  # 1 = beracun, 0 = bisa dimakan
print(df.shape)
print(df.head())
print(y.value_counts())
print("Data kosong:", df.isna().sum().sum())
print("Data duplikat:", df.duplicated().sum())

# %% 3. Split data latih dan uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# %% 4. Model + hyperparameter tuning (5-fold cross-validation)
kandidat = {
    "Logistic Regression": (LogisticRegression(max_iter=5000),
                            {"model__C": [0.01, 0.1, 1, 10, 100]}),
    "SVM": (SVC(probability=True, random_state=42),
            {"model__C": [0.1, 1, 10], "model__kernel": ["rbf", "linear"]}),
    "Random Forest": (RandomForestClassifier(random_state=42),
                      {"model__n_estimators": [100, 200], "model__max_depth": [None, 5, 10],
                       "model__min_samples_split": [2, 5]}),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
hasil, model_terbaik = [], {}
for nama, (model, params) in kandidat.items():
    pipe = Pipeline([("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ("model", model)])
    grid = GridSearchCV(pipe, params, cv=cv, scoring="f1_macro", n_jobs=-1)
    grid.fit(X_train, y_train)
    pred = grid.predict(X_test)
    model_terbaik[nama] = grid.best_estimator_
    hasil.append({"Model": nama, "F1 CV": grid.best_score_,
                  "Akurasi Uji": accuracy_score(y_test, pred),
                  "Presisi": precision_score(y_test, pred, average="macro"),
                  "Recall": recall_score(y_test, pred, average="macro"),
                  "F1 Uji": f1_score(y_test, pred, average="macro")})
    print(nama, "->", grid.best_params_)

# %% 5. Perbandingan model (dipilih berdasarkan F1 CV, bukan data uji)
tabel = pd.DataFrame(hasil).set_index("Model").round(4)
print(tabel)
terbaik = tabel["F1 CV"].idxmax()
pred = model_terbaik[terbaik].predict(X_test)
print("Model terbaik:", terbaik)
print(classification_report(y_test, pred, target_names=["Bisa dimakan", "Beracun"]))
print(confusion_matrix(y_test, pred))

tabel.to_csv("hasil_perbandingan_model.csv")

# %% 6. Simpan model
joblib.dump({"model": model_terbaik[terbaik], "nama": terbaik, "tabel": tabel,
             "pilihan": {c: sorted(X[c].unique()) for c in X},
             "umum": X.mode().iloc[0].to_dict()}, "model.joblib")
print("model.joblib tersimpan")

# %% 7. Simpan model terbaik dan metadata
import json
joblib.dump(model_terbaik[terbaik], "model_terbaik.joblib")
meta = {"model_terbaik": terbaik,
        "parameter": model_terbaik[terbaik].named_steps["model"].get_params(),
        "label": {"0": "Bisa dimakan", "1": "Beracun"},
        "fitur": list(X.columns),
        "hasil": tabel.to_dict(orient="index")}
with open("meta.json", "w") as f:
    json.dump(meta, f, indent=2, default=str)
for nama_file in ["model.joblib", "model_terbaik.joblib", "meta.json"]:
    print(nama_file, "->", os.path.abspath(nama_file), os.path.exists(nama_file))

# %% 8. Gabungkan jadi ZIP lalu otomatis terunduh (di Google Colab)
import zipfile
with zipfile.ZipFile("hasil_model.zip", "w") as z:
    for nama_file in ["model.joblib", "model_terbaik.joblib", "meta.json",
                      "hasil_perbandingan_model.csv"]:
        z.write(nama_file)
print("hasil_model.zip siap")
try:
    from google.colab import files
    files.download("hasil_model.zip")
except ImportError:
    pass  # bukan di Colab
