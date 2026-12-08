"""
Müşteri Ayrılma (Churn) Tahmini - Makine Öğrenmesi Ara Ödevi

Amaç:
    Temel makine öğrenmesi akışını bir sınıflandırma problemi üzerinde uygulamak:
    veri okuma, inceleme, ön işleme, öznitelik üretme, train-validation-test
    bölme, model eğitimi ve değerlendirme.

Kullanılan kütüphaneler:
    numpy, pandas, scikit-learn

Çalıştırma:
    1) pip install -r requirements.txt
    2) python churn_odev.py
    (musteri_verisi.csv yoksa kod örnek veriyi kendisi oluşturur.)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RASTGELE = 42
VERI_DOSYASI = Path(__file__).parent / "musteri_verisi.csv"


def veri_olustur(n=500):
    """Örnek (sentetik) müşteri verisi oluşturur."""
    rng = np.random.default_rng(RASTGELE)
    df = pd.DataFrame({
        "yas": rng.integers(18, 70, n),
        "gelir": rng.normal(35000, 10000, n).clip(15000, 70000).round(),
        "abonelik_suresi": rng.integers(1, 61, n),  # ay
        "destek_talebi_sayisi": rng.poisson(1.5, n),
        "sehir": rng.choice(["İstanbul", "Ankara", "İzmir", "Bursa"], n),
        "uyelik_tipi": rng.choice(["Temel", "Standart", "Premium"], n, p=[0.5, 0.3, 0.2]),
    })

    # Ayrılma olasılığı: çok destek talebi ve kısa abonelik riski artırır
    skor = (-0.2
            + 0.8 * df["destek_talebi_sayisi"]
            - 0.06 * df["abonelik_suresi"]
            - 0.00002 * (df["gelir"] - 35000)
            + df["uyelik_tipi"].map({"Temel": 0.7, "Standart": 0.0, "Premium": -0.8}))
    olasilik = 1 / (1 + np.exp(-skor))
    df["churn"] = (rng.random(n) < olasilik).astype(int)

    # Eksik değer adımını uygulayabilmek için bazı hücreleri boşaltıyoruz
    for sutun, adet in [("yas", 15), ("gelir", 20), ("sehir", 10)]:
        df.loc[rng.choice(n, adet, replace=False), sutun] = np.nan
    return df


def baslik(metin):
    print(f"\n{'=' * 60}\n{metin}\n{'=' * 60}")


def main():
    # 1) Veriyi hazırlama
    if not VERI_DOSYASI.exists():
        veri_olustur().to_csv(VERI_DOSYASI, index=False)
    df = pd.read_csv(VERI_DOSYASI)

    # 2) Veri inceleme
    baslik("VERİ İNCELEME")
    print(df.head().to_string())
    print(f"\nSatır, sütun sayısı: {df.shape}")
    print("\nHedef değişken dağılımı:")
    print(df["churn"].value_counts())
    print(df["churn"].value_counts(normalize=True).round(3))

    # 3) Eksik değer kontrolü
    # Doldurma işlemi aşağıda Pipeline içinde, sadece train verisinden
    # öğrenilerek yapılır. Böylece veri sızıntısı (data leakage) olmaz.
    baslik("EKSİK DEĞER KONTROLÜ")
    print(df.isnull().sum())

    # 4) Öznitelik üretme
    df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
    df["abonelik_yili"] = df["abonelik_suresi"] / 12
    # abonelik_yili, abonelik_suresi ile aynı bilgiyi taşıdığı için
    # modelde ay sütunu yerine yıl sütununu kullanıyoruz.

    sayisal = ["yas", "gelir", "abonelik_yili", "destek_talebi_sayisi",
               "destek_talebi_var_mi"]
    kategorik = ["sehir", "uyelik_tipi"]

    X = df[sayisal + kategorik]
    y = df["churn"]

    # 5) Train (%60) - Validation (%20) - Test (%20)
    X_train, X_gecici, y_train, y_gecici = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RASTGELE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_gecici, y_gecici, test_size=0.5, stratify=y_gecici, random_state=RASTGELE)

    baslik("VERİ BÖLME")
    print(f"Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

    # 6) Ön işleme: eksik değer doldurma, ölçekleme, One-Hot Encoding
    on_isleme = ColumnTransformer([
        ("sayisal", Pipeline([
            ("doldur", SimpleImputer(strategy="median")),
            ("olcekle", StandardScaler()),
        ]), sayisal),
        ("kategorik", Pipeline([
            ("doldur", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), kategorik),
    ])

    # 7) Modelleri eğitme ve validation üzerinde karşılaştırma
    modeller = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN (k=11)": KNeighborsClassifier(n_neighbors=11),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RASTGELE),
    }

    egitilmis = {}
    sonuclar = []
    for ad, model in modeller.items():
        akis = Pipeline([("on_isleme", clone(on_isleme)),
                         ("model", model)])
        akis.fit(X_train, y_train)
        tahmin = akis.predict(X_val)
        egitilmis[ad] = akis
        sonuclar.append({
            "model": ad,
            "accuracy": accuracy_score(y_val, tahmin),
            "precision": precision_score(y_val, tahmin, zero_division=0),
            "recall": recall_score(y_val, tahmin),
            "f1": f1_score(y_val, tahmin),
        })

    # Churn probleminde hem precision hem recall önemli olduğu için F1'e bakıyoruz
    tablo = pd.DataFrame(sonuclar).sort_values("f1", ascending=False)
    baslik("VALIDATION SONUÇLARI")
    print(tablo.to_string(index=False, float_format="%.3f"))

    # 8) Seçilen modeli test verisinde değerlendirme
    en_iyi = tablo.iloc[0]["model"]
    tahmin = egitilmis[en_iyi].predict(X_test)

    baslik(f"TEST SONUÇLARI - {en_iyi}")
    print("Confusion Matrix (satır: gerçek, sütun: tahmin)")
    print(pd.DataFrame(confusion_matrix(y_test, tahmin),
                       index=["Gerçek 0", "Gerçek 1"],
                       columns=["Tahmin 0", "Tahmin 1"]))
    acc = accuracy_score(y_test, tahmin)
    pre = precision_score(y_test, tahmin, zero_division=0)
    rec = recall_score(y_test, tahmin)
    f1 = f1_score(y_test, tahmin)
    print(f"\nAccuracy : {acc:.3f}")
    print(f"Precision: {pre:.3f}")
    print(f"Recall   : {rec:.3f}")
    print(f"F1-score : {f1:.3f}")

    # 9) Yorum
    fark = tablo.iloc[0]["f1"] - tablo.iloc[1]["f1"]
    baslik("YORUM")
    print(f"Validation F1 skoruna göre en iyi model: {en_iyi}")
    print(f"En yakın rakibiyle F1 farkı: {fark:.3f}")
    if fark < 0.05:
        print("Fark küçük: validation seti sadece 100 satır olduğu için bu modelin "
              "gerçekten daha iyi olduğu söylenemez.")
    if en_iyi == "Decision Tree":
        print("Olası neden: Ağaç, destek talebi ve abonelik süresi üzerindeki eşik "
              "kurallarıyla bu bölmede biraz daha fazla ayrılan müşteri yakaladı.")
    print(f"Test F1: {f1:.3f}, recall: {rec:.3f} "
          f"(ayrılan {int(y_test.sum())} müşterinin {int((tahmin[y_test == 1] == 1).sum())} tanesi yakalandı).")


if __name__ == "__main__":
    main()
