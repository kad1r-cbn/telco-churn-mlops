# 🚀 Telco Churn Prediction Engine | End-to-End MLOps Platform

Bu proje, telekomünikasyon sektöründeki müşterilerin ayrılma (churn) riskini tahmin etmek ve müşteri elde tutma (retention) stratejilerini otomatize etmek için geliştirilmiş, **uçtan uca (end-to-end) bir makine öğrenmesi web servisidir.**

Proje sadece bir model eğitiminden ibaret değildir; eğitilmiş modelin bir API (FastAPI) arkasına yerleştirildiği, Docker ile izole edilerek platform bağımsız hale getirildiği ve son kullanıcılar için modern, interaktif bir arayüzle (Jinja2 & Chart.js) donatıldığı tam yığın (full-stack) bir veri ürünüdür.

---

## 🎯 1. Proje Vizyonu ve İş Değeri (Business Value)

Bir telekom şirketinde yeni müşteri kazanmanın maliyeti, mevcut müşteriyi elde tutmaktan ortalama 5 kat daha yüksektir. Bu sistemin amacı:

1. **Erken Tespit:** Ayrılma eğiliminde olan müşterileri makine öğrenmesi (Logistic Regression) ile yüksek doğrulukla önceden tespit etmek.
2. **Aksiyon Odaklılık:** Sadece risk oranını (% probability) vermekle kalmayıp, entegre "Kural Motoru" sayesinde müşteri profiline en uygun elde tutma teklifini (Örn: "Ücretsiz teknik destek", "Yıllık sözleşme indirimi") otonom olarak sunmak.

---

## 🏗️ 2. Sistem Mimarisi ve Teknoloji Yığını

Sistem, "Backend for Frontend" (BFF) mantığıyla tek bir Docker kapsülü içinde hem API hem de arayüz hizmeti verecek şekilde tasarlanmıştır.

* **Makine Öğrenmesi:** `scikit-learn` (v1.2.2 - Sürüm sabitlenmiştir), `pandas`, `joblib`
* **Backend (API):** `FastAPI`, `Uvicorn` (Yüksek performanslı asenkron web sunucusu)
* **Frontend (Arayüz):** `Jinja2` (Şablon Motoru), `HTML/CSS`, `Vanilla JavaScript`, `Chart.js` (Dinamik Gauge grafikleri için)
* **DevOps / MLOps:** `Docker`, `Python 3.11-slim` (Minimal imaj boyutu)

---

## 📂 3. Proje Dizin Yapısı
```text
telco-churn-project/
│
├── app.py                  # FastAPI uygulaması, endpoint'ler ve kural motoru
├── Dockerfile              # Konteyner inşa talimatları (Python 3.11-slim tabanlı)
├── requirements.txt        # Proje bağımlılıkları (Versiyon çivilemesi yapılmıştır)
├── churn_pipeline.pkl      # Eğitilmiş Scikit-Learn makine öğrenmesi modeli
│
└── templates/
    └── index.html          # Jinja2 ile render edilen yüksek kontrastlı UI/UX arayüzü
```

---

## ⚙️ 4. Kurulum ve Çalıştırma (Deployment)

Projenin dışa bağımlılıklarını ortadan kaldırmak için **Docker** kullanılmıştır. Bilgisayarınızda (Windows/Mac/Linux) Docker kurulu olması yeterlidir. Terminal üzerinden sistemi ayağa kaldırmak için aşağıdaki adımları izleyin:

**Adım 1: İmajı İnşa Edin (Build Phase)**  
Projeyi bağımlılıklarıyla birlikte izole bir Linux ortamında paketler.
```bash
docker build -t telco-churn-api .
```

**Adım 2: Konteyneri Çalıştırın (Run Phase)**  
Paketlenen sistemi 8000 portundan dış dünyaya açar.
```bash
docker run -p 8000:8000 telco-churn-api
```

**Adım 3: Sisteme Erişin**  
Tarayıcınızı açın ve aşağıdaki bağlantılara gidin:
* **Kullanıcı Arayüzü:** [http://localhost:8000](http://localhost:8000)
* **API Dokümantasyonu (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 📊 5. Makine Öğrenmesi Modeli ve Özellikler (Features)

Sistem, müşteri demografisi, hesap bilgileri ve kullanılan hizmetleri analiz eder. Modelin (Pipeline) beklediği ana girdi (feature) formatları şunlardır:

* **Demografi:** `gender`, `SeniorCitizen` (0/1), `Partner`, `Dependents`
* **Hizmet Kullanımı:** `tenure` (Abonelik süresi - Ay), `PhoneService`, `InternetService` (DSL/Fiber/No), `OnlineSecurity`, `TechSupport` vb.
* **Finansal Veriler:** `Contract` (Month-to-month, One year, Two year), `MonthlyCharges`, `TotalCharges`, `PaymentMethod`

---

## 🔌 6. API Kullanımı (Geliştiriciler İçin)

Proje, sadece arayüzle değil, diğer mikroservislerle veya CRM sistemleriyle entegre çalışabilecek bir REST API sunar.

* **Endpoint:** `POST /predict`
* **Content-Type:** `application/json`

**Örnek JSON İsteği (Request):**
```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 2,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 75.50,
  "TotalCharges": 151.00
}
```

**Örnek JSON Çıktısı (Response):**
```json
{
  "prediction": 1,
  "probability": 0.82,
  "retention_recommendation": "Aylık faturada %15 indirim yapın ve yıllık sözleşmeye geçmeye ikna edin.",
  "status": "success"
}
```

---

## ⚠️ 7. Geliştirici Notları ve Kararlar

* **Versiyon Çakışması (Dependency Hell):** `scikit-learn` modellerinin pickling süreçlerinde yaşanan `multi_class` özelliği uyuşmazlığını önlemek için, `requirements.txt` dosyasında versiyon sabitlemesi (pinning) yapılmış ve Docker baz imajı `python:3.11-slim` olarak güncellenmiştir.
* **UI Mimarisinde Fetch API:** Arayüzdeki form gönderimleri, sayfa yenilenmesini engellemek ve asenkron veri akışı sağlamak için JavaScript `Fetch API` kullanılarak doğrudan `/predict` endpointine bağlanmıştır.