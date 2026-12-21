FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY marketlens marketlens
COPY dashboard dashboard
COPY config.yaml .
ENV PYTHONUNBUFFERED=1
