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
// VARSAYILAN DURUMU BAŞLATMA
// ═══════════════════════════════════════════════════
// Sayfa ilk yüklendiğinde boş kalmaması için varsayılan bir şablon oluşturur
function initializeDefaultState() {
    currentFeatures = {};
    for (let i = 1; i <= 28; i++) {
        currentFeatures[`V${i}`] = 0.0;
    }
    currentFeatures['scaled_amount'] = 0.0;
    currentFeatures['scaled_time'] = 0.0;
    currentAmount = 100.00;
    currentActual = null;

    // Arayüzü güncelle
    document.getElementById('amount-input').value = currentAmount.toFixed(2);

    const grid = document.getElementById('features-grid');
    grid.innerHTML = '';
    for (let i = 1; i <= 28; i++) {
        const key = `V${i}`;
        const div = document.createElement('div');
        div.className = 'feature-input-group';
        div.innerHTML = `
            <label for="input-${key}">${key}</label>
            <input type="number" id="input-${key}" class="feature-input" value="0.000000" step="0.000001" oninput="updateFeatureValue('${key}', this.value)">
        `;
        grid.appendChild(div);
    }

    // Analiz butonunu aktif yap
    document.getElementById('predict-btn').disabled = false;

    // Yükleme durumu mesajını güncelle
    const loadedText = document.getElementById('loaded-type');
    loadedText.textContent = "Varsayılan şablon yüklendi (Özel)";
    loadedText.className = "loaded-type edited";
    loadedText.classList.remove('hidden');
}

// ═══════════════════════════════════════════════════
// GİRİŞ ALANLARINI GÜNCELLEME VE DURUM TAKİBİ
// ═══════════════════════════════════════════════════
// Kullanıcı herhangi bir V parametresini güncellediğinde çalışır
function updateFeatureValue(key, val) {
    if (currentFeatures) {
        currentFeatures[key] = parseFloat(val) || 0.0;
        
        // Değerler değiştiği için gerçek sınıf artık geçersiz
        currentActual = null;
        const loadedText = document.getElementById('loaded-type');
        loadedText.textContent = "Islem duzenlendi (Ozel)";
        loadedText.className = "loaded-type edited";

        // Varsa eski sonucu gizle
        document.getElementById('result').classList.add('hidden');
    }
}

// Kullanıcı işlem tutarını güncellediğinde çalışır
function onAmountChange() {
    currentActual = null;
    const loadedText = document.getElementById('loaded-type');
    loadedText.textContent = "Islem duzenlendi (Ozel)";
    loadedText.className = "loaded-type edited";

    // Varsa eski sonucu gizle
    document.getElementById('result').classList.add('hidden');
}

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

        // İşlem tutarını giriş kutusuna yaz
        document.getElementById('amount-input').value = currentAmount.toFixed(2);

        // Teknik özellikleri grid'e input kutusu olarak yaz
        const grid = document.getElementById('features-grid');
        grid.innerHTML = '';
        for (const [key, value] of Object.entries(currentFeatures)) {
            if (key === 'scaled_amount' || key === 'scaled_time') continue;

            const div = document.createElement('div');
            div.className = 'feature-input-group';
            div.innerHTML = `
                <label for="input-${key}">${key}</label>
                <input type="number" id="input-${key}" class="feature-input" value="${Number(value).toFixed(6)}" step="0.000001" oninput="updateFeatureValue('${key}', this.value)">
            `;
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
        loadedText.className = "loaded-type";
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

    // Güncel işlem tutarını al ve özelliklere ekle
    const amountVal = parseFloat(document.getElementById('amount-input').value);
    if (!isNaN(amountVal) && amountVal >= 0) {
        currentFeatures['amount'] = amountVal;
    } else {
        alert('Lütfen geçerli bir işlem tutarı girin!');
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

// Sayfa ilk yüklendiğinde varsayılan boş şablonu kur
window.addEventListener('DOMContentLoaded', initializeDefaultState);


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
