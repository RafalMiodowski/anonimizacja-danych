# Obraz aplikacji Synth-anon (obliczenia na CPU).
# Budowanie:   docker build -t synth-anon .
# Uruchomienie: docker run --rm -p 8501:8501 -v "${PWD}/wyniki:/app/wyniki" synth-anon

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# PyTorch tylko na CPU: obraz jest kilka razy mniejszy niż z bibliotekami CUDA.
RUN pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY .streamlit/ .streamlit/
COPY synthanon/ synthanon/
COPY app.py .
COPY data/przyklad.csv data/

# Aplikacja nie działa jako administrator kontenera.
RUN useradd --create-home synth && mkdir wyniki && chown synth wyniki
USER synth

EXPOSE 8501
VOLUME /app/wyniki

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["python", "-m", "streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]