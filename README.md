# Müşteri Kaybı (Churn) Tahmini ve Basit API Servisi

Bu proje, Kaggle'da bulunan Telco Customer Churn veri setini kullanarak müşteri kaybını tahmin eden uçtan uca bir veri bilimi çalışmasıdır.

## 🚀 Projenin Amacı
Telekom sektöründeki müşterilerin hizmeti bırakıp bırakmayacağını tahmin edebilecek bir makine öğrenmesi modeli eğitmek ve bu modeli bir REST API olarak dışarıya sunmaktır.

## 📁 Dosya Yapısı
- `train.py`: Veri okuma, ön işleme, model eğitimi (Random Forest ve Lojistik Regresyon karşılaştırması) ve modeli `pickle/joblib` formatında dışa aktarma işlemlerini yapar.
- `app.py`: FastAPI ile yazılmış, tahmin üreten ve müşteriyi elde tutmak için kampanya tavsiyeleri dönen web servisidir.
- `requirements.txt`: Projenin bağımlılıklarıdır.

## 🛠️ Kurulum
Projenin sorunsuz çalışması için Python yüklü ortamınızda öncelikle gerekli paketleri kurmalısınız:
```bash
pip install -r requirements.txt
```

Veri setiniz olan `WA_Fn-UseC_-Telco-Customer-Churn.csv` dosyasını ana dizin altında `data/` isimli bir klasör oluşturup onun içine yerleştirin.
*Klasör Yapısı Şöyle Olmalı:*
- data/WA_Fn-UseC_-Telco-Customer-Churn.csv
- model/ (Eğitim sonrası otomatik oluşturulacak)
- train.py
- app.py
- requirements.txt

## 🧠 Model Eğitimi (Train)
Aşağıdaki komutu çalıştırarak veriyi hazırlayıp modelleri eğitebilirsiniz. Sistem iki model (Random Forest ve Lojistik Regresyon) deneyip en iyi olanı seçecektir.
```bash
python train.py
```
Bu işlem bittikten sonra `model/churn_pipeline.pkl` adında bir dosya oluştuğunu göreceksiniz.

## 🌐 API Servisini Başlatma (App)
Modeli eğittikten sonra API'yi yayına almak için şu komutu çalıştırın:
```bash
python app.py
```
Sunucu başladığında tarayıcınızdan şu adrese giderek API'nin detaylarını görebilir ve test edebilirsiniz:
👉 **[http://localhost:8000/docs](http://localhost:8000/docs)**

## ✨ Swagger (Docs) Üzerinden Test
Tarayıcıda açtığınız Docs ekranında `/predict` metoduna tıklayıp **"Try it out"** dedikten sonra aşağıdaki örnek JSON'ı yapıştırıp Execute diyebilirsiniz:

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 1,
  "PhoneService": "No",
  "MultipleLines": "No phone service",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85,
  "TotalCharges": 29.85
}
```
API size müşterinin ayrılma ihtimalini ve yapılması gereken tavsiyeyi dönecektir!
