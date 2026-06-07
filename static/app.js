/*
 * app.js - Fraud Detection Web Arayüzü JavaScript
 * =================================================
 * Bu dosya 3 ana iş yapar:
 *   1. loadSample() → API'den örnek işlem çeker, formu doldurur
 *   2. predict()    → Yüklü işlemi API'ye gönderir, tahmin alır
 *   3. showResult() → Tahmin sonucunu ekranda gösterir
 *
 * fetch() API'si ile Flask backend'e HTTP istekleri gönderir.
 */

// ─── Global Değişkenler ───
let currentFeatures = null;   // Şu an yüklü olan işlem özellikleri (V1-V28 + scaled değerler)
let currentActual = null;     // Gerçek sınıf etiketi (doğrulama/karşılaştırma için)
let currentAmount = null;     // Orijinal dolar tutarı (gösterim için)


// ═══════════════════════════════════════════════════
// ÖRNEK İŞLEM YÜKLEME
// ═══════════════════════════════════════════════════
// type parametresi: 'normal', 'fraud' veya 'random'
// Flask API'deki /sample endpoint'ine GET isteği atar

async function loadSample(type) {
    try {
        // API'ye istek at: /sample?type=fraud gibi
        const response = await fetch(`/sample?type=${type}`);
        const data = await response.json();

        // Gelen veriyi global değişkenlere kaydet
        currentFeatures = data.features;
        currentActual = data.actual_label;
        currentAmount = data.original_amount;

        // ── UI Güncellemeleri ──

        // İşlem tutarını göster
        document.getElementById('amount-value').textContent = `$${currentAmount.toFixed(2)}`;

        // Teknik özellikleri grid'e yaz
        const grid = document.getElementById('features-grid');
        grid.innerHTML = '';
        for (const [key, value] of Object.entries(currentFeatures)) {
            const div = document.createElement('div');
            div.className = 'feature-item';
            div.textContent = `${key}: ${Number(value).toFixed(3)}`;
            grid.appendChild(div);
        }

        // Analiz butonunu aktif yap
        document.getElementById('predict-btn').disabled = false;

        // Önceki sonucu gizle (varsa)
        document.getElementById('result').classList.add('hidden');

        // Hangi tür yüklendiğini göster
        const loadedText = document.getElementById('loaded-type');
        const typeLabel = type === 'fraud' ? 'Fraud' : type === 'normal' ? 'Normal' : 'Rastgele';
        loadedText.textContent = `${typeLabel} islem yuklendi`;
        loadedText.classList.remove('hidden');

        // Aktif buton stilini güncelle
        document.querySelectorAll('.sample-btn').forEach(btn => btn.classList.remove('active'));
        document.getElementById(`btn-${type}`).classList.add('active');

    } catch (error) {
        alert('Ornek yuklenirken hata olustu: ' + error.message);
    }
}


// ═══════════════════════════════════════════════════
// TAHMİN YAPMA
// ═══════════════════════════════════════════════════
// Yüklü işlemi Flask API'nin /predict endpoint'ine POST eder
// ve dönen sonucu showResult() ile ekranda gösterir

async function predict() {
    // Güvenlik kontrolü: işlem yüklenmemişse uyar
    if (!currentFeatures) {
        alert('Lutfen once bir ornek islem yukleyin!');
        return;
    }

    try {
        // POST isteği: JSON formatında feature'ları gönder
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ features: currentFeatures })
        });

        const result = await response.json();

        // API hata döndüyse kullanıcıya göster
        if (result.error) {
            alert('Hata: ' + result.error);
            return;
        }

        // Sonucu ekranda göster
        showResult(result);

    } catch (error) {
        alert('Tahmin yapilirken hata olustu: ' + error.message);
    }
}


// ═══════════════════════════════════════════════════
// SONUCU GÖSTERME
// ═══════════════════════════════════════════════════
// API'den gelen tahmin sonucunu görsel olarak ekrana basar
// result objesi: { prediction, probability, label, risk_level }

function showResult(result) {
    const card = document.getElementById('result');
    const isFraud = result.prediction === 1;
    const percentage = (result.probability * 100).toFixed(1);

    // Kart stilini ayarla (fraud=kırmızı, normal=yeşil)
    card.className = `result-card ${isFraud ? 'fraud' : 'normal'}`;

    // Sonuç kartının HTML içeriğini oluştur
    card.innerHTML = `
        <div class="result-icon">${isFraud ? '🚨' : '✅'}</div>
        <div class="result-label">${isFraud ? 'FRAUD TESPIT EDILDI' : 'NORMAL ISLEM'}</div>

        <div class="result-details">
            <div class="result-detail">
                <label>Fraud Olasiligi</label>
                <span>${percentage}%</span>
            </div>
            <div class="result-detail">
                <label>Risk Seviyesi</label>
                <span>${result.risk_level}</span>
            </div>
        </div>

        <div class="progress-bar">
            <div class="progress-fill"
                 style="width: ${percentage}%;
                        background: ${isFraud ? '#e74c3c' : '#27ae60'};">
            </div>
        </div>

        ${currentActual ? `
            <div class="actual-label">
                Gercek Sinif: <strong>${currentActual}</strong>
                ${currentActual === result.label ? ' - Dogru tahmin' : ' - Yanlis tahmin'}
            </div>
        ` : ''}
    `;

    // Kartı görünür yap ve kaydır
    card.classList.remove('hidden');
    card.scrollIntoView({ behavior: 'smooth' });
}
