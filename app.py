"""
app.py - Flask Web API Sunucusu
================================
Eğitilmiş fraud detection modelini web arayüzü üzerinden sunar.

NASIL ÇALIŞIR?
  1. Kaydedilmiş modeli yükler (train_model.py tarafından oluşturulmuş)
  2. Web sayfası sunar (templates/index.html)
  3. /predict endpoint'i ile tahmin yapar
  4. /sample endpoint'i ile demo için örnek işlem verir

Flask nedir?
  Python'un en popüler web framework'ü. Minimal ve basit.
  @app.route() dekoratörü ile URL'lere Python fonksiyonları bağlarsın.

Kullanım:
  1. Önce: python train_model.py  (modeli eğit ve kaydet)
  2. Sonra: python app.py          (API'yi başlat)
  3. Tarayıcıda: http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
import joblib
import json
import pandas as pd
import numpy as np

# ─── Flask uygulamasını oluştur ───
# __name__: Flask'a bu dosyanın ana modül olduğunu söyler
# templates ve static klasörlerini otomatik bulur
app = Flask(__name__)

# ─── Eğitilmiş modeli ve yardımcı dosyaları yükle ───
# joblib.load() ile daha önce kaydedilen Python objelerini geri yüklüyoruz
model = joblib.load('models/fraud_model.pkl')
amount_scaler = joblib.load('models/amount_scaler.pkl')

# Feature isimleri: modelin beklediği sütun sıralaması
with open('models/feature_names.json', 'r') as f:
    feature_names = json.load(f)

# Demo için kaydedilmiş örnek işlemler
sample_df = pd.read_csv('models/sample_transactions.csv')


# ─── ROUTE: Ana Sayfa ───
# GET / → index.html dosyasını döndürür
@app.route('/')
def index():
    """Web arayüzünü gösterir (templates/index.html)"""
    return render_template('index.html')


# ─── ROUTE: Tahmin API'si ───
# POST /predict → JSON al, tahmin döndür
@app.route('/predict', methods=['POST'])
def predict():
    """
    İşlem verisi alır, fraud tahmini döndürür.

    Input JSON örneği:
        {"features": {"V1": 1.2, "V2": -0.5, ..., "scaled_amount": 0.3}}

    Output JSON örneği:
        {"prediction": 1, "probability": 0.87, "label": "Fraud", "risk_level": "Yuksek"}
    """
    try:
        data = request.get_json()
        features = data['features']

        # Eğer istemci raw 'amount' gönderdiyse, onu scaled_amount'a dönüştür
        if 'amount' in features:
            raw_amount = float(features['amount'])
            features['scaled_amount'] = float(amount_scaler.transform([[raw_amount]])[0][0])

        # Feature'ları modelin beklediği sıraya göre DataFrame'e çevir
        # Sıralama önemli! Model eğitimindeki sıra ile aynı olmalı.
        input_df = pd.DataFrame([features], columns=feature_names)

        # predict(): 0 veya 1 döner (Normal veya Fraud)
        prediction = int(model.predict(input_df)[0])

        # predict_proba(): Her sınıf için olasılık döner
        # [0] → Normal olasılığı, [1] → Fraud olasılığı
        probability = float(model.predict_proba(input_df)[0][1])

        # Risk seviyesi: olasılığa göre etiket
        if probability > 0.7:
            risk = 'Yuksek'
        elif probability > 0.3:
            risk = 'Orta'
        else:
            risk = 'Dusuk'

        return jsonify({
            'prediction': prediction,
            'probability': round(probability, 4),
            'label': 'Fraud' if prediction == 1 else 'Normal',
            'risk_level': risk
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ─── ROUTE: Örnek İşlem Getir ───
# GET /sample?type=fraud → demo için örnek veri döndür
@app.route('/sample', methods=['GET'])
def get_sample():
    """
    Demo amaçlı rastgele bir örnek işlem döndürür.
    URL parametresi: ?type=fraud / ?type=normal / (boş=rastgele)
    """
    sample_type = request.args.get('type', 'random')

    # İstenen türe göre filtrele
    if sample_type == 'fraud':
        filtered = sample_df[sample_df['actual_class'] == 1]
    elif sample_type == 'normal':
        filtered = sample_df[sample_df['actual_class'] == 0]
    else:
        filtered = sample_df

    # Rastgele bir satır seç
    sample = filtered.sample(1)

    # actual_class'ı ayır (bu tahmin için değil, doğrulama için)
    features = sample.drop('actual_class', axis=1).iloc[0].to_dict()
    actual = int(sample['actual_class'].iloc[0])

    # scaled_amount → orijinal dolar tutarına geri çevir (kullanıcıya göstermek için)
    # inverse_transform: scaler'ın yaptığı dönüşümü tersine çevirir
    original_amount = float(
        amount_scaler.inverse_transform([[features['scaled_amount']]])[0][0]
    )

    return jsonify({
        'features': features,
        'actual_class': actual,
        'actual_label': 'Fraud' if actual == 1 else 'Normal',
        'original_amount': round(abs(original_amount), 2)
    })


# ─── Uygulamayı Başlat ───
if __name__ == '__main__':
    print("Fraud Detection API baslatiliyor...")
    print("Tarayicida acin: http://localhost:5000")
    # debug=True: Kod değişince sunucu otomatik yeniden başlar
    app.run(debug=True, port=5000)
