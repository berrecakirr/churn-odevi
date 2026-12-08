# Müşteri Ayrılma (Churn) Tahmini

## Amaç
Temel makine öğrenmesi akışını bir sınıflandırma problemi üzerinde uygulamak: veri inceleme, ön işleme, öznitelik üretme, train-validation-test bölme, model eğitimi ve değerlendirme.

## Veri
`musteri_verisi.csv`: Python ile üretilmiş **sentetik** 500 satırlık müşteri verisi. Hedef değişken `churn` (0 = kalır, 1 = ayrılır; yaklaşık %41 ayrılır). Eksik değer adımını uygulayabilmek için `yas`, `gelir` ve `sehir` sütunlarında bazı hücreler boş bırakılmıştır.

## Nasıl çalıştırılır
```bash
pip install -r requirements.txt
python churn_odev.py
```

## Yapılan adımlar
- Eksik değerler: sayısal sütunlarda medyan, kategorik sütunlarda en sık değer
- One-Hot Encoding (`sehir`, `uyelik_tipi`) ve StandardScaler (sayısal sütunlar)
- Yeni öznitelikler: `destek_talebi_var_mi`, `abonelik_yili` (modelde `abonelik_suresi` yerine kullanıldı)
- %60 train, %20 validation, %20 test (stratify ile)
- Doldurma ve ölçekleme yalnızca train verisinden öğrenildi (veri sızıntısını önlemek için)

## Validation sonuçları
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Decision Tree | 0.740 | 0.714 | 0.610 | 0.658 |
| Logistic Regression | 0.730 | 0.719 | 0.561 | 0.630 |
| KNN (k=11) | 0.730 | 0.719 | 0.561 | 0.630 |

## Test sonuçları (Decision Tree)
Accuracy 0.670, Precision 0.605, Recall 0.561, F1 0.582

| | Tahmin 0 | Tahmin 1 |
|---|---|---|
| Gerçek 0 | 44 | 15 |
| Gerçek 1 | 18 | 23 |

## Yorum
Validation F1 skoruna göre Decision Tree seçildi. Ancak fark çok küçük (0.658 ve 0.630) ve validation seti 100 satır olduğu için bu modelin gerçekten daha iyi olduğu söylenemez. Veri doğrusal bir skorla üretildiğinden, daha büyük veride Logistic Regression'ın en az onun kadar iyi olması beklenir.

Test F1 skoru (0.582) validation skorundan düşük. Model ayrılan 41 müşterinin 23'ünü yakaladı. Geliştirmek için cross-validation, hiperparametre araması ve karar eşiğini düşürerek recall artırma denenebilir.
