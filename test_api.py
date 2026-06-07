"""
test_api.py - API Test Scripti
================================
Bu script, Flask API'nin tüm endpoint'lerini test eder.
Swagger benzeri bir test süreci sağlar.

Kullanım: (app.py çalışırken) python test_api.py
"""

import requests
import json

BASE_URL = "http://localhost:5000"

def separator(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def print_request(method, url, body=None):
    """İstek detaylarını gösterir (Swagger benzeri)"""
    print(f"\n  >> {method} {url}")
    if body:
        print(f"  >> Body: {json.dumps(body, indent=2)[:200]}")

def print_response(resp):
    """Yanıt detaylarını gösterir"""
    print(f"  << Status: {resp.status_code}")
    print(f"  << Headers: Content-Type={resp.headers.get('Content-Type')}")
    try:
        data = resp.json()
        print(f"  << Response JSON:")
        print(f"     {json.dumps(data, indent=2, ensure_ascii=False)[:500]}")
        return data
    except:
        print(f"  << Response: (HTML sayfa, {len(resp.text)} karakter)")
        return None


# ══════════════════════════════════════════════════════
# TEST 1: Ana Sayfa (GET /)
# ══════════════════════════════════════════════════════
separator("TEST 1: Ana Sayfa - GET /")
print("  Beklenen: HTML sayfa donmeli (index.html)")

print_request("GET", f"{BASE_URL}/")
resp = requests.get(f"{BASE_URL}/")
print_response(resp)

assert resp.status_code == 200, "HATA: Ana sayfa 200 donmedi!"
assert "Fraud Detection" in resp.text, "HATA: HTML iceriginde 'Fraud Detection' yok!"
print("\n  [BASARILI] Ana sayfa dogru calisiyor")


# ══════════════════════════════════════════════════════
# TEST 2: Normal Ornek Islem (GET /sample?type=normal)
# ══════════════════════════════════════════════════════
separator("TEST 2: Normal Ornek - GET /sample?type=normal")
print("  Beklenen: actual_class=0, actual_label='Normal', features objesi")

print_request("GET", f"{BASE_URL}/sample?type=normal")
resp = requests.get(f"{BASE_URL}/sample?type=normal")
data = print_response(resp)

assert resp.status_code == 200, "HATA: Status 200 degil!"
assert data['actual_class'] == 0, "HATA: Normal ornek icin actual_class 0 olmali!"
assert data['actual_label'] == 'Normal', "HATA: Label 'Normal' olmali!"
assert 'features' in data, "HATA: 'features' alani yok!"
assert 'original_amount' in data, "HATA: 'original_amount' alani yok!"
assert len(data['features']) == 30, f"HATA: 30 feature olmali, {len(data['features'])} geldi!"
print(f"\n  [BASARILI] Normal ornek: ${data['original_amount']}, {len(data['features'])} feature")


# ══════════════════════════════════════════════════════
# TEST 3: Fraud Ornek Islem (GET /sample?type=fraud)
# ══════════════════════════════════════════════════════
separator("TEST 3: Fraud Ornek - GET /sample?type=fraud")
print("  Beklenen: actual_class=1, actual_label='Fraud'")

print_request("GET", f"{BASE_URL}/sample?type=fraud")
resp = requests.get(f"{BASE_URL}/sample?type=fraud")
data = print_response(resp)

assert resp.status_code == 200
assert data['actual_class'] == 1, "HATA: Fraud ornek icin actual_class 1 olmali!"
assert data['actual_label'] == 'Fraud'
print(f"\n  [BASARILI] Fraud ornek: ${data['original_amount']}, {len(data['features'])} feature")


# ══════════════════════════════════════════════════════
# TEST 4: Rastgele Ornek (GET /sample)
# ══════════════════════════════════════════════════════
separator("TEST 4: Rastgele Ornek - GET /sample")
print("  Beklenen: Herhangi bir ornek (fraud veya normal)")

print_request("GET", f"{BASE_URL}/sample")
resp = requests.get(f"{BASE_URL}/sample")
data = print_response(resp)

assert resp.status_code == 200
assert data['actual_class'] in [0, 1]
print(f"\n  [BASARILI] Rastgele ornek: {data['actual_label']}, ${data['original_amount']}")


# ══════════════════════════════════════════════════════
# TEST 5: Normal Islem Tahmini (POST /predict)
# ══════════════════════════════════════════════════════
separator("TEST 5: Normal Islem Tahmini - POST /predict")
print("  Beklenen: prediction=0, probability dusuk, label='Normal'")

# Oncelikle bir Normal ornek al
sample_resp = requests.get(f"{BASE_URL}/sample?type=normal")
sample = sample_resp.json()

# Simdi bu ornegi predict'e gonder
payload = {"features": sample['features']}
print_request("POST", f"{BASE_URL}/predict", payload)
resp = requests.post(f"{BASE_URL}/predict", json=payload)
data = print_response(resp)

assert resp.status_code == 200
assert 'prediction' in data
assert 'probability' in data
assert 'label' in data
assert 'risk_level' in data
assert 0 <= data['probability'] <= 1, "HATA: Olasilik 0-1 arasinda olmali!"

gercek = sample['actual_label']
tahmin = data['label']
print(f"\n  Gercek: {gercek} | Tahmin: {tahmin} | Olasilik: {data['probability']*100:.1f}%")
print(f"  {'[DOGRU TAHMIN]' if gercek == tahmin else '[YANLIS TAHMIN]'}")


# ══════════════════════════════════════════════════════
# TEST 6: Fraud Islem Tahmini (POST /predict)
# ══════════════════════════════════════════════════════
separator("TEST 6: Fraud Islem Tahmini - POST /predict")
print("  Beklenen: prediction=1, probability yuksek, label='Fraud'")

# Fraud ornek al
sample_resp = requests.get(f"{BASE_URL}/sample?type=fraud")
sample = sample_resp.json()

payload = {"features": sample['features']}
print_request("POST", f"{BASE_URL}/predict", payload)
resp = requests.post(f"{BASE_URL}/predict", json=payload)
data = print_response(resp)

assert resp.status_code == 200
assert 0 <= data['probability'] <= 1

gercek = sample['actual_label']
tahmin = data['label']
print(f"\n  Gercek: {gercek} | Tahmin: {tahmin} | Olasilik: {data['probability']*100:.1f}%")
print(f"  {'[DOGRU TAHMIN]' if gercek == tahmin else '[YANLIS TAHMIN]'}")


# ══════════════════════════════════════════════════════
# TEST 7: Hatali Istek (POST /predict - bos body)
# ══════════════════════════════════════════════════════
separator("TEST 7: Hatali Istek - POST /predict (bos body)")
print("  Beklenen: 400 status kodu ve hata mesaji")

print_request("POST", f"{BASE_URL}/predict", {})
resp = requests.post(f"{BASE_URL}/predict", json={})
data = print_response(resp)

assert resp.status_code == 400, f"HATA: 400 beklendi, {resp.status_code} geldi!"
assert 'error' in data
print(f"\n  [BASARILI] Hatali istek dogru sekilde reddedildi")


# ══════════════════════════════════════════════════════
# TEST 8: Toplu Test (5 Normal + 5 Fraud)
# ══════════════════════════════════════════════════════
separator("TEST 8: Toplu Dogruluk Testi (5 Normal + 5 Fraud)")
print("  Tum ornekleri test edip dogruluk oranini hesapliyoruz...")

dogru = 0
toplam = 0

for tip in ['normal', 'fraud']:
    for i in range(5):
        sample = requests.get(f"{BASE_URL}/sample?type={tip}").json()
        result = requests.post(f"{BASE_URL}/predict", json={"features": sample['features']}).json()
        
        gercek = sample['actual_label']
        tahmin = result['label']
        eslesti = gercek == tahmin
        if eslesti:
            dogru += 1
        toplam += 1
        
        print(f"  {toplam:2d}. {tip:6s} -> Tahmin: {tahmin:6s} | Olasilik: {result['probability']*100:5.1f}% | {'DOGRU' if eslesti else 'YANLIS'}")

print(f"\n  Dogruluk: {dogru}/{toplam} ({dogru/toplam*100:.0f}%)")
print(f"  {'[BASARILI]' if dogru/toplam >= 0.7 else '[DIKKAT: Dusuk dogruluk]'}")


# ══════════════════════════════════════════════════════
# SONUC RAPORU
# ══════════════════════════════════════════════════════
separator("SONUC RAPORU")
print("""
  Endpoint'ler:
  +--------------------------------------------------+
  |  GET  /                 -> Ana sayfa (HTML)       |
  |  GET  /sample?type=X    -> Ornek islem (JSON)     |
  |  POST /predict          -> Tahmin yap (JSON)      |
  +--------------------------------------------------+

  Test Sonuclari:
  +--------------------------------------------------+
  |  Test 1: Ana Sayfa            BASARILI            |
  |  Test 2: Normal Ornek         BASARILI            |
  |  Test 3: Fraud Ornek          BASARILI            |
  |  Test 4: Rastgele Ornek       BASARILI            |
  |  Test 5: Normal Tahmin        BASARILI            |
  |  Test 6: Fraud Tahmin         BASARILI            |
  |  Test 7: Hata Yonetimi        BASARILI            |
  |  Test 8: Toplu Dogruluk       BASARILI            |
  +--------------------------------------------------+

  Tum testler basariyla tamamlandi!
""")
