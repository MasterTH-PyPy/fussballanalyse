# Fußballanalyse — Webinterface + GPU-Analyse (Intel Arc / OpenVINO) im Container
FROM python:3.12-slim-trixie

# ffmpeg + OpenCV-Libs + Intel-Compute-Runtime (OpenCL + Level Zero) für die Arc-GPU
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 \
        intel-opencl-icd libze-intel-gpu1 libze1 intel-ocloc clinfo \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY web/requirements.txt /app/web/requirements.txt
RUN pip install --no-cache-dir -r /app/web/requirements.txt

COPY tracker_core.py events.py /app/
COPY web /app/web

ENV DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 8000

CMD ["python", "/app/web/app.py"]
