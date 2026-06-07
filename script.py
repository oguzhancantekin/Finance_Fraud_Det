import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# --- 1. ADIM: VERİ YÜKLEME ---
df = pd.read_csv(r'data/creditcard.csv')

# --- 2. ADIM: ÖLÇEKLENDİRME (SCALING) ---
# Amount ve Time sütunlarını modelin anlayacağı küçük ölçeklere getiriyoruz
scaler = StandardScaler()
df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['scaled_time'] = scaler.fit_transform(df['Time'].values.reshape(-1, 1))
df.drop(['Time', 'Amount'], axis=1, inplace=True)

# --- 3. ADIM: VERİYİ DENGELEME (UNDERSAMPLING) ---
# Fraud verilerini ayırıyoruz
fraud_df = df[df['Class'] == 1]
# Normal verilerden de 492 adet rastgele seçiyoruz
normal_df = df[df['Class'] == 0].sample(n=len(fraud_df), random_state=42)

# İki seti birleştirip karıştırıyoruz
balanced_df = pd.concat([fraud_df, normal_df]).sample(frac=1, random_state=42)

# --- 4. ADIM: MODEL İÇİN VERİ HAZIRLIĞI ---
# Hedef değişkeni (Class) ve özellikleri ayırıyoruz
X = balanced_df.drop('Class', axis=1)
y = balanced_df['Class']

# Veriyi %80 Eğitim ve %20 Test olarak bölüyoruz[cite: 1]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- 5. ADIM: XGBOOST MODEL EĞİTİMİ ---
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42
)

# Modeli eğitiyoruz
model.fit(X_train, y_train)

# --- 6. ADIM: TAHMİN VE ANALİZ ---
y_pred = model.predict(X_test)

# Sonuçları ekrana basalım
print("--- Model Performans Raporu ---")
print(classification_report(y_test, y_pred))

# Hata Matrisi (Confusion Matrix) Görselleştirme

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Sahte'], yticklabels=['Normal', 'Sahte'])
plt.xlabel('Tahmin Edilen')
plt.ylabel('Gerçek Değer')
plt.title('Hata Matrisi (Confusion Matrix)')
plt.show()