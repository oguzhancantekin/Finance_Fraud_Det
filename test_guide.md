# 🧪 Fraud Detection API — Test Rehberi

## Sistem Mimarisi

```mermaid
graph LR
    A["Tarayıcı (HTML/JS)"] -->|"GET /"| B["Flask API (app.py)"]
    A -->|"GET /sample?type=fraud"| B
    A -->|"POST /predict (JSON)"| B
    B -->|"model.predict()"| C["XGBoost Model (fraud_model.pkl)"]
    B -->|"model.predict_proba()"| C
    C -->|"0 veya 1 + olasılık"| B
    B -->|"JSON Response"| A
```

---

## API Endpoint'leri

### 1️⃣ `GET /` — Ana Sayfa

| Özellik | Değer |
|---|---|
| **URL** | `http://localhost:5000/` |
| **Method** | GET |
| **Dönen** | HTML sayfa (index.html) |
| **Amaç** | Web arayüzünü tarayıcıda gösterir |

**Arka planda ne olur:**
```
Tarayıcı → GET / → Flask app.py → render_template('index.html') → HTML döner
                                    ↓
                              templates/index.html dosyasını okur
                              static/style.css ve app.js linklerini içerir
```

---

### 2️⃣ `GET /sample?type=X` — Örnek İşlem Getir

| Özellik | Değer |
|---|---|
| **URL** | `http://localhost:5000/sample?type=normal` |
| **Method** | GET |
| **Parametreler** | `type` = `normal`, `fraud`, veya boş (rastgele) |
| **Dönen** | JSON |
| **Amaç** | Demo için kaydedilmiş örnek işlem verir |

**Örnek Response (Normal):**
```json
{
  "actual_class": 0,
  "actual_label": "Normal",
  "original_amount": 2.29,
  "features": {
    "V1": -0.2116, "V2": 1.1723, "V3": 0.9512,
    "...": "...(30 feature)...",
    "scaled_amount": -0.3359, "scaled_time": 1.5282
  }
}
```

**Örnek Response (Fraud):**
```json
{
  "actual_class": 1,
  "actual_label": "Fraud",
  "original_amount": 1.0,
  "features": {
    "V1": -4.7105, "V2": 8.6362, "V3": -15.8404,
    "...": "...(30 feature)...",
    "scaled_amount": -0.3453, "scaled_time": -0.9234
  }
}
```

**Arka planda ne olur:**
```
JavaScript: fetch('/sample?type=fraud')
     ↓
Flask app.py: get_sample() fonksiyonu çalışır
     ↓
sample_transactions.csv'den filtreleme yapar (fraud/normal)
     ↓
Rastgele 1 satır seçer
     ↓
amount_scaler.inverse_transform() ile orijinal tutarı hesaplar
     ↓
JSON olarak döner → JavaScript formu doldurur
```

---

### 3️⃣ `POST /predict` — Tahmin Yap

| Özellik | Değer |
|---|---|
| **URL** | `http://localhost:5000/predict` |
| **Method** | POST |
| **Content-Type** | application/json |
| **Body** | `{"features": {"V1": ..., "V2": ..., ..., "scaled_amount": ...}}` |
| **Dönen** | JSON (tahmin + olasılık + risk seviyesi) |
| **Amaç** | İşlem verisini analiz edip fraud tahmini yapar |

**Gönderilen (Request Body):**
```json
{
  "features": {
    "V1": -0.2116, "V2": 1.1723, "V3": 0.9512,
    "V4": -0.4532, "V5": 0.1132, "V6": 0.2345,
    "...30 feature toplam...",
    "scaled_amount": -0.3359, "scaled_time": 1.5282
  }
}
```

**Dönen (Response) — Normal İşlem:**
```json
{
  "prediction": 0,
  "probability": 0.016,
  "label": "Normal",
  "risk_level": "Dusuk"
}
```

**Dönen (Response) — Fraud İşlem:**
```json
{
  "prediction": 1,
  "probability": 0.9995,
  "label": "Fraud",
  "risk_level": "Yuksek"
}
```

**Dönen (Response) — Hatalı İstek:**
```json
// Status: 400
{ "error": "'features'" }
```

**Arka planda ne olur:**
```
JavaScript: fetch('/predict', {method: 'POST', body: JSON.stringify({features: ...})})
     ↓
Flask app.py: predict() fonksiyonu çalışır
     ↓
request.get_json() ile JSON body'yi okur
     ↓
pd.DataFrame([features], columns=feature_names) → Doğru sıralı DataFrame oluşturur
     ↓
model.predict(input_df)       → 0 veya 1 (sınıf)
model.predict_proba(input_df) → [normal_olasılık, fraud_olasılık]
     ↓
Risk seviyesi hesaplar: >0.7 Yüksek, >0.3 Orta, <0.3 Düşük
     ↓
JSON olarak döner → JavaScript sonuç kartını oluşturur (yeşil/kırmızı)
```

---

## Test Sonuçları

> [!NOTE]
> `python test_api.py` komutu ile tüm testler otomatik çalıştırılır.

| # | Test | Sonuç | Detay |
|---|---|---|---|
| 1 | `GET /` Ana Sayfa | ✅ 200 | HTML döndü, "Fraud Detection" içeriyor |
| 2 | `GET /sample?type=normal` | ✅ 200 | actual_class=0, 30 feature, amount=$2.29 |
| 3 | `GET /sample?type=fraud` | ✅ 200 | actual_class=1, 30 feature, amount=$1.00 |
| 4 | `GET /sample` Rastgele | ✅ 200 | Fraud veya Normal döndü |
| 5 | `POST /predict` Normal | ✅ 200 | prediction=0, probability=1.6%, Düşük risk |
| 6 | `POST /predict` Fraud | ✅ 200 | prediction=1, probability=99.95%, Yüksek risk |
| 7 | `POST /predict` Hatalı body | ✅ 400 | Hata mesajı döndü |
| 8 | Toplu test (10 işlem) | ✅ 10/10 | %100 doğruluk |

---

## Adım Adım Manuel Test

### Adım 1: Sunucuyu Başlat
```bash
python app.py
# Çıktı: Running on http://127.0.0.1:5000
```

### Adım 2: Tarayıcıda Aç
`http://localhost:5000` adresine git. Arayüz yüklenecek.

### Adım 3: Normal İşlem Test Et
1. **"Normal Islem"** butonuna tıkla
2. Tutar alanında gerçek bir dolar tutarı görünecek
3. **"Islemi Analiz Et"** butonuna tıkla
4. ✅ Yeşil kart: "NORMAL ISLEM", düşük olasılık (%1-5 arası)

### Adım 4: Fraud İşlem Test Et
1. **"Fraud Islem"** butonuna tıkla
2. **"Islemi Analiz Et"** butonuna tıkla
3. 🚨 Kırmızı kart: "FRAUD TESPIT EDILDI", yüksek olasılık (%80-100 arası)

### Adım 5: Rastgele Test
1. **"Rastgele"** butonuna birkaç kez tıkla
2. Her seferinde farklı bir işlem yüklenir
3. Analiz et ve "Gercek Sinif" ile karşılaştır

### Adım 6: Otomatik Test
```bash
python test_api.py
# 8 test otomatik çalışır, tüm endpoint'ler kontrol edilir
```

---

## Tam Akış Diyagramı

```mermaid
sequenceDiagram
    participant U as Kullanıcı
    participant B as Tarayıcı (JS)
    participant F as Flask API
    participant M as XGBoost Model

    U->>B: Sayfayı açar (localhost:5000)
    B->>F: GET /
    F-->>B: index.html + style.css + app.js

    U->>B: "Fraud Islem" butonuna tıklar
    B->>F: GET /sample?type=fraud
    F->>F: CSV'den rastgele fraud satır seç
    F->>F: inverse_transform(scaled_amount)
    F-->>B: JSON {features, actual_label, original_amount}
    B->>B: Formu doldur (tutar + V1-V28)

    U->>B: "Islemi Analiz Et" butonuna tıklar
    B->>F: POST /predict {features: {...}}
    F->>F: DataFrame oluştur (doğru sıralama)
    F->>M: model.predict(input_df)
    M-->>F: prediction = 1
    F->>M: model.predict_proba(input_df)
    M-->>F: probability = [0.0005, 0.9995]
    F->>F: risk_level = "Yuksek"
    F-->>B: JSON {prediction:1, probability:0.9995, label:"Fraud", risk_level:"Yuksek"}
    B->>B: Kırmızı sonuç kartı göster 🚨
```
