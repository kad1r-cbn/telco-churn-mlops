import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# Grafikler için genel tema ayarı
sns.set_theme(style="whitegrid")


def load_and_clean_data(file_path):
    print("1. Veri Yükleniyor ve Temizleniyor...")
    # Veriyi oku
    df = pd.read_csv(r'C:\Users\kilic\OneDrive\Masaüstü\ders notları\WA_Fn-UseC_-Telco-Customer-Churn.csv')

    # Veri setinin ilk bakışı
    print(f"Veri seti boyutu: {df.shape}")

    # TotalCharges kolonundaki boşlukları (space) NaN ile değiştirip float'a çevirme
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # Eksik verileri kontrol etme
    missing_values = df.isnull().sum()
    if missing_values['TotalCharges'] > 0:
        print(
            f"TotalCharges kolonunda {missing_values['TotalCharges']} adet eksik veri bulundu. Bunlar 0 ile dolduruluyor.")
        # Yeni başlayan müşteriler (tenure=0) olduğu için toplam ücretleri 0 olarak kabul edebiliriz
        df['TotalCharges'] = df['TotalCharges'].fillna(0)

    # customerID model tahmini için anlamsızdır, veri setinden çıkarıyoruz
    df.drop('customerID', axis=1, inplace=True)

    return df


def perform_eda(df):
    print("\n2. Keşifsel Veri Analizi (EDA) Başlıyor...")

    # Hedef değişken (Churn) dağılımı
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='Churn', palette='viridis')
    plt.title('Müşteri Kaybı (Churn) Dağılımı')
    plt.show()

    # Sayısal değişkenlerin Churn ile ilişkisi
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for i, col in enumerate(num_cols):
        sns.boxplot(data=df, x='Churn', y=col, ax=axes[i], palette='viridis')
        axes[i].set_title(f'{col} ve Churn İlişkisi')

    plt.tight_layout()
    plt.show()

    # Önemli kategorik değişkenlerin Churn ile ilişkisi (Örn: Sözleşme Tipi)
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='Contract', hue='Churn', palette='viridis')
    plt.title('Sözleşme Tipine Göre Müşteri Kaybı')
    plt.show()


def preprocess_data(df):
    print("\n3. Veri Ön İşleme (Modellemeye Hazırlık) Yapılıyor...")
    df_processed = df.copy()

    # Hedef değişkeni (Churn) Yes/No'dan 1/0'a çevirme
    df_processed['Churn'] = df_processed['Churn'].map({'Yes': 1, 'No': 0})

    # Kategorik kolonları ayırma
    categorical_cols = df_processed.select_dtypes(include=['object']).columns

    # İki sınıflı (Binary) kategorik değişkenler için Label Encoding
    le = LabelEncoder()
    for col in categorical_cols:
        if df_processed[col].nunique() == 2:
            df_processed[col] = le.fit_transform(df_processed[col])

    # İkiden fazla sınıfı olan kategorik değişkenler için One-Hot Encoding (pd.get_dummies)
    # drop_first=True parametresi "Dummy Variable Trap"i önler
    df_processed = pd.get_dummies(df_processed, drop_first=True)

    print(f"İşlenmiş veri seti boyutu: {df_processed.shape}")
    return df_processed


if __name__ == "__main__":
    # Dosya yolunu kendi sistemine göre güncelle (Örn: 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
    FILE_PATH = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'

    try:
        # 1. Adım: Veri Yükleme ve Temizleme
        df_clean = load_and_clean_data(FILE_PATH)

        # 2. Adım: Görselleştirme (EDA)
        perform_eda(df_clean)


        df_ready = preprocess_data(df_clean)


        print("\nModelleme için hazır veri setinin ilk 5 satırı:")
        print(df_ready.head())


        # df_ready.to_csv('processed_telco_churn.csv', index=False)
        print("\nİşlem Başarılı! Veri seti artık model eğitimine hazır.")

    except FileNotFoundError:
        print(f"Hata: '{FILE_PATH}' dosyası bulunamadı. Lütfen veri setinin yolunu kontrol et.")