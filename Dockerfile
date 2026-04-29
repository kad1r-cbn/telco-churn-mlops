# Temel Python imajını al
FROM python:3.11-slim

# Çalışma dizinini belirle
WORKDIR /app

# Gereksinimleri kopyala ve kur
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Tüm kodları ve model dosyasını kopyala
COPY . .

# API'yi dış dünyaya açacak portu belirt
EXPOSE 8000

# Uvicorn sunucusunu başlat
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]