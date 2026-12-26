# StockN in a container. The README has the commands to build and run it.
FROM python:3.14-slim

# Models, the 8-bit BART and saved reports all go in /data, so one volume keeps them.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/data/huggingface \
    CONVERTED_MODEL_DIR=/data/bart \
    OUTPUT_DIR=/data/reports

WORKDIR /app

# Packages first: this slow layer is reused until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Don't run as root. /data must belong to the new user before it becomes a volume.
RUN useradd --create-home stockn && mkdir /data && chown stockn /data
USER stockn
VOLUME /data

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"]

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
