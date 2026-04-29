from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import uvicorn
import os
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi import Request

app = FastAPI(

    title="Müşteri Kaybı (Churn) Tahmini API Servisi", 
    description="Telekom müşterilerinin ayrılma (churn) olasılığını tahmin eden ve teklif üreten API.",
    version="1.0"
)
templates = Jinja2Templates(directory="templates")

# Global model değişkeni
model = None

# Modeli yükleme işlemi (API başlarken)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
#MODEL_PATH = os.path.join(BASE_DIR, "model", "churn_pipeline.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "churn_pipeline.pkl")
try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"Model başarıyla yüklendi: {MODEL_PATH}")
    else:
        print(f"UYARI: {MODEL_PATH} bulunamadı. Lütfen önce train.py dosyasını çalıştırın.")
except Exception as e:
    print(f"Model yüklenirken hata oluştu: {e}")

# Müşteri verisi için Pydantic Doğrulama Sınıfı (Missing columns eklendi)
class CustomerInput(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str        # Eksikti, eklendi
    DeviceProtection: str    # Eksikti, eklendi
    TechSupport: str
    StreamingTV: str         # Eksikti, eklendi
    StreamingMovies: str     # Eksikti, eklendi
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str       # Eksikti, eklendi
    MonthlyCharges: float
    TotalCharges: float

# Basit kural tabanlı teklif üretme motoru
def generate_retention_offer(data: dict, probability: float):
    if data.get("MonthlyCharges", 0) > 80:
        return "Özel indirim paketi teklif et"
    elif data.get("Contract") == "Month-to-month":
        return "Yıllık sözleşme için özel kampanya sun"
    elif data.get("TechSupport") == "No":
        return "Ücretsiz teknik destek paketi hediye et"
    elif probability > 0.7:
        return "Müşteri başarı ekibini acil olarak ata"
    else:
        return "Şu an için özel bir işleme gerek yok"

#@app.get("/")
#def home():
 #   return {
  #      "message": "Telco Churn Tahmin API Servisine Hoş Geldiniz!",
   #     "docs": "Swagger arayüzü ve API testi için tarayıcıda '/docs' adresine gidin."
   # }

@app.post("/predict")
def predict(customer: CustomerInput):
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail="Model yüklü değil. Lütfen önce modeli eğitin (train.py) ve API'yi yeniden başlatın."
        )
        
    try:
        # Pydantic modelini dictionary'e çeviriyoruz
        input_dict = customer.dict()
        
        # Modeli beslemek için DataFrame'e çeviriyoruz (Pipeline için gereklidir)
        input_df = pd.DataFrame([input_dict])

        # Model Tahminleri
        prediction = model.predict(input_df)[0]
        # Predict_proba çıktısı genelde [0 kalma olasılığı, 1 gitme olasılığı] şeklindedir
        probability = model.predict_proba(input_df)[0][1]

        # Müşteriyi tutmak için öneri üret
        recommendation = generate_retention_offer(input_dict, probability)

        return {
            "prediction": prediction,
            "probability": round(float(probability), 2),
            "retention_recommendation": recommendation,
            "status": "success"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Tahmin işlemi sırasında hata oluştu: {str(e)}"
        )

@app.get("/health")
def health():
    return {
        "status": "healthy", 
        "model_loaded": model is not None
    }
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    # Parametreleri açıkça (keyword arguments) belirterek versiyon çakışmalarını eziyoruz.
    return templates.TemplateResponse(request=request, name="index.html")

if __name__ == "__main__":
    # Uvicorn ile sunucuyu başlat (http://localhost:8000)
    uvicorn.run(app, host="0.0.0.0", port=8000)
