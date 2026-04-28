import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

def main():
    print("="*50)
    print("MÜŞTERİ KAYBI (CHURN) MODEL EĞİTİMİ")
    print("="*50)
    
    print("Veri yükleniyor...")
    
    # Veri setini okuma
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(BASE_DIR, "data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    try:
        df = pd.read_csv(data_path)
        print(f"Veri başarıyla okundu. Şekli: {df.shape}")
    except FileNotFoundError:
        print(f"HATA: '{data_path}' bulunamadı.")
        print("Lütfen veri setini (CSV) 'data' klasörü içine koyduğunuzdan emin olun.")
        print("İşlem sonlandırılıyor...")
        return

    # Gereksiz kolon temizliği
    df.drop("customerID", axis=1, inplace=True, errors="ignore")

    # TotalCharges kolonunu düzeltme (Boşlukları sayısal tipe zorlama ve Median ile doldurma)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Hedef (Target) ve Özellikler (Features) ayrımı
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # Kategorik ve Numerik kolonları otomatik belirleme
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X.select_dtypes(exclude=["object"]).columns.tolist()
    
    print(f"\nTespit edilen numerik kolonlar ({len(numerical_cols)}): {numerical_cols}")
    print(f"Tespit edilen kategorik kolonlar ({len(categorical_cols)}): {categorical_cols}")

    # Ön İşleme (Preprocessing) Adımları
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numerical_cols),
        ("cat", categorical_transformer, categorical_cols)
    ])

    # Eğitim ve Test Setlerine Ayırma (Train/Test Split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    # ---------------------------------------------------------
    # 1. Model: Random Forest
    # ---------------------------------------------------------
    print("\n[1] Random Forest Modeli Eğitiliyor...")
    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=200, random_state=42))
    ])
    
    rf_pipeline.fit(X_train, y_train)
    rf_preds = rf_pipeline.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    print(f"Random Forest Doğruluk (Accuracy): {rf_acc:.4f}")

    # ---------------------------------------------------------
    # 2. Model: Lojistik Regresyon
    # ---------------------------------------------------------
    print("\n[2] Lojistik Regresyon Modeli Eğitiliyor...")
    lr_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000, random_state=42))
    ])
    
    lr_pipeline.fit(X_train, y_train)
    lr_preds = lr_pipeline.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_preds)
    print(f"Lojistik Regresyon Doğruluk (Accuracy): {lr_acc:.4f}")

    # ---------------------------------------------------------
    # Model Karşılaştırma ve Kaydetme
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("MODEL KARŞILAŞTIRMA SONUCU")
    print("="*50)
    
    # "model" klasörünün olduğundan emin ol
    model_dir = os.path.join(BASE_DIR, "model")
    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, "churn_pipeline.pkl")
    
    if rf_acc >= lr_acc:
        print("=> Random Forest daha başarılı bulundu!")
        print("\nSınıflandırma Raporu (Random Forest):")
        print(classification_report(y_test, rf_preds))
        
        joblib.dump(rf_pipeline, save_path)
        print(f"Random Forest modeli başarıyla '{save_path}' konumuna kaydedildi.")
    else:
        print("=> Lojistik Regresyon daha başarılı bulundu!")
        print("\nSınıflandırma Raporu (Lojistik Regresyon):")
        print(classification_report(y_test, lr_preds))
        
        joblib.dump(lr_pipeline, save_path)
        print(f"Lojistik Regresyon modeli başarıyla '{save_path}' konumuna kaydedildi.")
        
    print("\nİşlem tamamlandı! Artık API servisini (app.py) başlatabilirsiniz.")

if __name__ == "__main__":
    main()
