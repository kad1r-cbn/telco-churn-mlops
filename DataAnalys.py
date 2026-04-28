import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Çıktıların terminalde daha okunaklı ve kesilmeden görünmesi için pandas ayarları:
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

print("="*50)
print("1. VERİ OKUMA VE İLK İNCELEME")
print("="*50)
# Raw string (r) ile dosya yolundaki kaçış karakteri hatalarını engelliyoruz
dosya_yolu = r'C:\Users\kilic\OneDrive\Masaüstü\ders notları\WA_Fn-UseC_-Telco-Customer-Churn.csv'
df = pd.read_csv(dosya_yolu)

print("Veri Seti Boyutu (Satır, Sütun):", df.shape)
print("\nİlk 5 Satır:\n", df.head())

# Sütun isimlerinin başındaki/sonundaki boşlukları silip, aralardaki boşlukları '_' ile değiştirme (Notebook'taki işlem)
df.columns = [s.strip().replace(' ', '_') for s in df.columns]

print("\n" + "="*50)
print("2. VERİ SEÇİMİ VE DİLİMLEME (SLICING)")
print("="*50)
# Sadece ilk 4 satırı ve ilk 5 sütunu getirme (iloc kullanımı)
print("İlk 4 satır ve ilk 5 sütun:\n", df.iloc[0:4, 0:5])

# Sadece Aylık Ücret (MonthlyCharges) kolonunun ilk 5 değeri
print("\nAylık Ücret (MonthlyCharges) ilk 5 değer:\n", df['MonthlyCharges'].iloc[0:5])


print("\n" + "="*50)
print("3. TANIMLAYICI İSTATİSTİKLER (DESCRIPTIVE STATISTICS)")
print("="*50)
# Sayısal veri içeren sütunların istatistiksel özeti (ortalama, standart sapma, min, max vb.)
print("Temel İstatistiksel Özet:\n", df.describe())
print("\nToplam Müşteri Sayısı:", len(df))
print("Aylık Ücretlerin Ortalaması:", df['MonthlyCharges'].mean())


print("\n" + "="*50)
print("4. EKSİK VERİ (MISSING DATA) YÖNETİMİ")
print("="*50)
# TotalCharges kolonunu metinden sayısal tipe çeviriyoruz, hatalı boşlukları NaN yapıyoruz
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Boş (NaN) verileri tespit etme
eksik_veri_sayisi = df['TotalCharges'].isnull().sum()
print(f"Eksik veri sayısı (Doldurulmadan önce): {eksik_veri_sayisi}")

# Notebook'ta medyan ile doldurulmuş, biz yeni müşteri oldukları için 0 ile dolduruyoruz
df['TotalCharges'] = df['TotalCharges'].fillna(0)
print("Eksik veri sayısı (Doldurulduktan sonra):", df['TotalCharges'].isnull().sum())


print("\n" + "="*50)
print("5. KATEGORİK DEĞİŞKENLERİ DÖNÜŞTÜRME (DUMMY VARIABLES)")
print("="*50)
# customerID modelde işe yaramaz, kaldırıyoruz (Notebook'taki drop_first=True mantığına hazırlık)
df = df.drop(columns=['customerID'])

# pd.get_dummies ile metin olan kategorileri 0 ve 1'lere çeviriyoruz
# Notebook'taki gibi drop_first=True kullanarak "Kukla Değişken Tuzağı"nı engelliyoruz
df_encoded = pd.get_dummies(df, drop_first=True)

# Çıktıların anlaşılır olması için True/False'ları 1/0'a çevirelim
df_encoded = df_encoded.astype(float)

print("Kategorik değişkenler dönüştürüldükten sonra veri boyutu:", df_encoded.shape)
print("\nDönüştürülmüş verinin ilk 3 satırı:\n", df_encoded.head(3))


print("\n" + "="*50)
print("6. VERİ NORMALİZASYONU VE STANDARTLAŞTIRMA")
print("="*50)
# Ölçeklendirme işlemi sadece gerçek sayısal kolonlara uygulanır
sayisal_kolonlar = ['tenure', 'MonthlyCharges', 'TotalCharges']

# A. StandardScaler (Ortalamayı 0, Standart Sapmayı 1 yapar - Z-Score)
scaler_std = StandardScaler()
# Kopyasını alıyoruz ki orijinal veri bozulmasın
df_std = df_encoded.copy()
df_std[sayisal_kolonlar] = scaler_std.fit_transform(df_encoded[sayisal_kolonlar])
print("Standartlaştırılmış Veri (Sadece Sayısal Kolonlar - İlk 3 satır):\n", df_std[sayisal_kolonlar].head(3))

# B. MinMaxScaler (Tüm değerleri 0 ile 1 arasına sıkıştırır)
scaler_minmax = MinMaxScaler()
df_minmax = df_encoded.copy()
df_minmax[sayisal_kolonlar] = scaler_minmax.fit_transform(df_encoded[sayisal_kolonlar])
print("\nMin-Max Normalize Edilmiş Veri (Sadece Sayısal Kolonlar - İlk 3 satır):\n", df_minmax[sayisal_kolonlar].head(3))