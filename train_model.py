"""
train_model.py - Model Eğitimi ve Kaydetme
==========================================
Bu script, kredi kartı fraud detection modelini eğitir ve
Flask API'nin kullanması için modeli diske kaydeder.

Neden ayrı bir dosya?
  - app.py her çalıştığında modeli yeniden eğitmek gereksiz (dakikalar sürer)
  - Modeli bir kere eğitip kaydediyoruz, API sadece yükleyip kullanıyor

Kullanım: python train_model.py
Çıktı:    models/ klasöründe model dosyaları oluşturulur
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb
import joblib  # Modeli diske kaydetmek için (pickle'ın gelişmiş versiyonu)
import os
import json

print("=" * 50)
print("  Fraud Detection - Model Eğitimi")
print("=" * 50)

# ─────────────────────────────────────────────────
# 1. VERİ YÜKLEME
# ─────────────────────────────────────────────────
print("\n[1/7] Veri seti yukleniyor...")
df = pd.read_csv('data/creditcard.csv')

print(f"   Toplam islem: {len(df):,}")
print(f"   Fraud islem:  {len(df[df['Class'] == 1]):,} ({len(df[df['Class'] == 1])/len(df)*100:.3f}%)")
print(f"   Normal islem: {len(df[df['Class'] == 0]):,}")

# ─────────────────────────────────────────────────
# 2. ÖLÇEKLENDİRME (FEATURE SCALING)
# ─────────────────────────────────────────────────
# Amount ve Time, V1-V28'den çok farklı ölçeklerde.
# Örnek: Amount 0-25691 arası, V1-V28 ise -5 ile +5 arası.
# StandardScaler ile ortalaması 0, standart sapması 1 yapıyoruz.
# NOT: Amount ve Time için AYRI scaler kullanıyoruz çünkü
#      Amount scaler'ını API'de ters dönüşüm için kullanacağız.
print("\n[2/7] Ozellikler olceklendiriliyor...")

amount_scaler = StandardScaler()
time_scaler = StandardScaler()

df['scaled_amount'] = amount_scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['scaled_time'] = time_scaler.fit_transform(df['Time'].values.reshape(-1, 1))

# Orijinal sütunları kaldır (artık scaled versiyonları kullanacağız)
df.drop(['Time', 'Amount'], axis=1, inplace=True)

# ─────────────────────────────────────────────────
# 3. VERİ DENGELEME (UNDERSAMPLING)
# ─────────────────────────────────────────────────
# PROBLEM: Fraud sadece %0.17!
# Eğer dengeleme yapmazsak model "her şey Normal" demeyi öğrenir
# ve %99.83 doğruluk alır ama hiç fraud yakalayamaz.
# ÇÖZÜM: Normal işlem sayısını Fraud sayısına indiriyoruz.
print("\n[3/7] Veri dengeleniyor (undersampling)...")

fraud_df = df[df['Class'] == 1]
normal_df = df[df['Class'] == 0].sample(n=len(fraud_df), random_state=42)
balanced_df = pd.concat([fraud_df, normal_df]).sample(frac=1, random_state=42)

print(f"   Dengelenmis veri: {len(balanced_df)} islem (Fraud: {len(fraud_df)}, Normal: {len(normal_df)})")

# ─────────────────────────────────────────────────
# 4. EĞİTİM / TEST AYIRMA
# ─────────────────────────────────────────────────
# %80'i eğitim, %20'si test için ayırıyoruz.
# stratify=y: Her iki sette de fraud/normal oranı eşit olsun.
print("\n[4/7] Veri boluniyor (%80 egitim, %20 test)...")

X = balanced_df.drop('Class', axis=1)
y = balanced_df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Egitim seti: {len(X_train)} islem")
print(f"   Test seti:   {len(X_test)} islem")

# ─────────────────────────────────────────────────
# 5. MODEL EĞİTİMİ (XGBOOST)
# ─────────────────────────────────────────────────
# XGBoost: Gradient Boosting tabanlı güçlü bir ensemble algoritması.
# Birçok küçük karar ağacını (decision tree) sırayla eğitir,
# her yeni ağaç öncekinin hatalarını düzeltmeye çalışır.
print("\n[5/7] XGBoost modeli egitiliyor...")

model = xgb.XGBClassifier(
    n_estimators=100,    # 100 karar ağacı kullan
    max_depth=4,         # Her ağaç max 4 seviye derinlikte olsun
    learning_rate=0.1,   # Her ağacın katkısını 0.1 ile çarp (overfitting önleme)
    random_state=42      # Tekrarlanabilirlik için sabit tohum değeri
)

model.fit(X_train, y_train)

# ─────────────────────────────────────────────────
# 6. PERFORMANS DEĞERLENDİRME
# ─────────────────────────────────────────────────
print("\n[6/7] Model degerlendiriliyor...")

y_pred = model.predict(X_test)
# predict_proba: Her sınıf için olasılık döner → [:, 1] fraud olasılığı
y_proba = model.predict_proba(X_test)[:, 1]

print("\n" + classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))
print(f"ROC-AUC Skoru: {roc_auc_score(y_test, y_proba):.4f}")

cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(f"   True Negative  (Dogru Normal): {cm[0][0]}")
print(f"   False Positive (Yanlis Fraud): {cm[0][1]}")
print(f"   False Negative (Kacan Fraud):  {cm[1][0]}")
print(f"   True Positive  (Dogru Fraud):  {cm[1][1]}")

# ─────────────────────────────────────────────────
# 7. MODELİ VE VERİLERİ DISKE KAYDETME
# ─────────────────────────────────────────────────
# joblib.dump() ile Python objelerini dosyaya kaydediyoruz.
# Böylece app.py bu dosyaları yükleyip tahmin yapabilir.
print("\n[7/7] Model ve veriler kaydediliyor...")

os.makedirs('models', exist_ok=True)

# Model → tahmin yapmak için
joblib.dump(model, 'models/fraud_model.pkl')

# Scaler'lar → API'de Amount'u orijinal değerine geri çevirmek için
joblib.dump(amount_scaler, 'models/amount_scaler.pkl')
joblib.dump(time_scaler, 'models/time_scaler.pkl')

# Feature (özellik) isimleri → API'de doğru sıralama için gerekli
feature_names = X.columns.tolist()
with open('models/feature_names.json', 'w') as f:
    json.dump(feature_names, f)

# Demo için örnek işlemler (5 fraud + 5 normal)
# Web arayüzünde "Örnek Yükle" butonları bu verileri kullanacak
sample_fraud = X_test[y_test == 1].head(5)
sample_normal = X_test[y_test == 0].head(5)
samples = pd.concat([sample_fraud, sample_normal])
samples['actual_class'] = pd.concat([
    y_test[y_test == 1].head(5),
    y_test[y_test == 0].head(5)
])
samples.to_csv('models/sample_transactions.csv', index=False)

print("\nTamamlandi! Kaydedilen dosyalar:")
print("   models/fraud_model.pkl         -> Egitilmis XGBoost modeli")
print("   models/amount_scaler.pkl       -> Amount olcekleyici")
print("   models/time_scaler.pkl         -> Time olcekleyici")
print("   models/feature_names.json      -> Ozellik isimleri")
print("   models/sample_transactions.csv -> Demo icin ornek islemler")
print("\nSimdi 'python app.py' ile API'yi baslatabilirsiniz!")
