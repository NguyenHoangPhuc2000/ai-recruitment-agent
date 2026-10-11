FROM python:3.10-slim

WORKDIR /app

# Cài đặt các thư viện hệ thống cần thiết
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt-get/lists/*

# Cài đặt dependencies từ requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip

# Cài đặt PyTorch bản CPU nhẹ và tăng thời gian chờ
RUN pip install --no-cache-dir --default-timeout=1000 torch --extra-index-url https://download.pytorch.org/whl/cpu

# Cài đặt các thư viện còn lại
RUN pip install --no-cache-dir --default-timeout=1000 -r requirements.txt

# Copy toàn bộ mã nguồn vào container
COPY . .

# Lệnh khởi chạy ứng dụng
CMD ["python", "src/main.py"]