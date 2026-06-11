# 🚨 AI/ML Tabanlı FinTech Dolandırıcılık Tespit Sistemi (Finance Fraud Detection)

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/flask-v3.0-green.svg)](https://flask.palletsprojects.com/)
[![XGBoost](https://img.shields.io/badge/xgboost-v2.0-orange.svg)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-v1.3-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Bu proje, finansal teknolojiler (FinTech) alanında yapay zeka ve makine öğrenmesi tabanlı çalışan, uçtan uca bir **Kredi Kartı Dolandırıcılık Tespit Sistemi (Fraud Detection)** uygulamasıdır. Proje; veri ön işlemeden model eğitimine, otomatik entegrasyon testlerinden interaktif web arayüzüne kadar tam kapsamlı bir yazılım çıktısı sunmaktadır.

---

## 🌟 Öne Çıkan Özellikler

*   **Güçlü Yapay Zeka Modeli:** Yapılandırılmış verilerde dünya standardı kabul edilen yüksek başarı oranlı **XGBoost Classifier** kullanılmıştır.
*   **İnteraktif Test Arayüzü:** Hazır şablon verilerin (Normal ve Fraud) test edilmesinin yanı sıra, kullanıcının işlem tutarı ve V1-V28 PCA değerlerini manuel değiştirerek simülasyon yapabileceği gelişmiş bir UI sunulmuştur.
*   **Eğitim ve İpucu Paneli:** Arayüz içinde PCA özelliklerinin ve Zaman kavramının ne anlama geldiğini gösteren, dolandırıcılık senaryolarının nasıl tetiklenebileceğini açıklayan yerleşik bir "Rehber Panel" yer alır.
*   **Dinamik Ölçeklendirme:** Kullanıcı arayüzden ham USD tutarı girdiğinde, backend'de yer alan StandardScaler (`amount_scaler.pkl`) bunu otomatik olarak dönüştürerek modele sokar (Geriye dönük uyumluluk korunmuştur).
*   **Otomatik Entegrasyon Testleri:** Sunucunun tüm uç noktalarını sorgulayarak API doğruluğunu ve hata yönetimini denetleyen `test_api.py` scripti entegre edilmiştir.

---

## 🛠️ Mimari Yapı ve Akış

```mermaid
graph LR
    User[Kullanıcı Arayüzü] -->|1. Ham Tutar & V Değerleri| Flask[Flask API Sunucusu]
    Flask -->|2. Tutar Ölçeklendirme| Scaler[Amount Scaler]
    Flask -->|3. Karar Analizi| XGBoost[XGBoost Model]
    XGBoost -->|4. Tahmin Sınıfı & Olasılık| Flask
    Flask -->|5. Görsel Sonuç Kartı| User
```

---

## 📂 Klasör Yapısı

*   `app.py`: Web arayüzünü sunan ve API tahmin isteklerini karşılayan Flask backend sunucusu.
*   `train_model.py`: Model eğitimi, veri dengeleme (undersampling) ve model çıktılarının kaydedilmesini sağlayan makine öğrenmesi pipeline'ı.
*   `script.py`: Model başarısını Confusion Matrix (Hata Matrisi) ile görselleştiren geliştirici sandbox dosyası.
*   `test_api.py`: Tüm backend endpoint'lerini doğrulayan entegrasyon test scripti.
*   `templates/`: Arayüzün HTML şablon dosyası (`index.html`).
*   `static/`: Tasarım kodları (`style.css`) ve tarayıcı taraflı frontend logic kodları (`app.js`).
*   `models/`: Canlı sunucunun kullandığı eğitilmiş model (`fraud_model.pkl`), StandardScaler nesneleri, özellik isimleri listesi ve demo şablon verileri.

---

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın
```bash
git clone https://github.com/kullanici-adiniz/Finance_Fraud_Det.git
cd Finance_Fraud_Det
```

### 2. Gerekli Kütüphaneleri Yükleyin
Proje dizininde bir sanal ortam oluşturup gerekli bağımlılıkları yükleyin:
```bash
pip install pandas numpy scikit-learn xgboost flask requests joblib
```
*(Grafikli yerel analiz için matplotlib ve seaborn kütüphanelerini de kurabilirsiniz: `pip install matplotlib seaborn`)*

### 3. Veri Setini Edinin ve Eğitimi Başlatın
1. Kaggle [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) veri setini indirin.
2. İndirdiğiniz `creditcard.csv` dosyasını projenin içerisindeki `data/` klasörüne yerleştirin: `data/creditcard.csv`.
3. Modeli eğitmek ve serialize etmek için eğitim scriptini çalıştırın:
   ```bash
   python train_model.py
   ```
   *Eğitim sonucunda `models/` klasörü altında model beyni (`fraud_model.pkl`), ölçekleyici parametreler ve demo şablonları otomatik olarak oluşturulacaktır.*

### 4. Uygulamayı Başlatın
Flask web sunucusunu çalıştırın:
```bash
python app.py
```
Sunucu başladığında tarayıcınızdan **`http://localhost:5000`** adresine giderek interaktif dolandırıcılık tespit arayüzünü kullanmaya başlayabilirsiniz.

### 5. Otomatik API Testlerini Koşturun
Sunucu arka planda çalışırken, entegrasyon testlerini çalıştırmak için şu komutu çalıştırın:
```bash
python test_api.py
```

---

## 🧠 Makine Öğrenmesi Detayları

*   **Sınıf Dengesizliği Çözümü (Undersampling):** Veri setinde normal işlemler ezici çoğunlukta olduğundan (%99.83 normal vs %0.17 fraud), modelin ezberlemesini önlemek adına 492 fraud işleminin yanına rastgele 492 normal işlem eklenerek dengeli bir veri kümesi oluşturulmuştur.
*   **Veri Ölçeklendirme (Feature Scaling):** Tutar ve Zaman kolonları `StandardScaler` (z-score normalizasyonu) ile ölçeklendirilmiştir.
*   **Model:** 100 karar ağacından oluşan ve aşırı öğrenmeyi önlemek adına max_depth'i 4 olarak kısıtlanmış **XGBoost Classifier** kullanılmıştır.
*   **Başarı Oranı (ROC-AUC):** Model, test verisi üzerinde **0.97 - 0.99** bandında mükemmel bir ayırt etme skoru vermektedir.

---

## 📄 Lisans
Bu proje MIT Lisansı ile lisanslanmıştır. Detaylar için `LICENSE` dosyasına göz atabilirsiniz.
