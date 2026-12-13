# Fußballanalyse — Webinterface + GPU-Analyse (Intel Arc / OpenVINO)
#
# Container-Basis: Ubuntu 24.04 + Intels offizielles Graphics-APT-Repo — der
# dokumentierte, abhängigkeits-saubere Weg für die Arc-Runtime. Das ist unabhängig
# vom Host: die Debian-VM liefert nur /dev/dri (Kernel-Treiber), die User-Space-
# Runtime (OpenCL + Level Zero) bringt der Container selbst mit.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# Grundpakete: Python, ffmpeg, OpenCV-Libs, Tools für die Repo-Einrichtung
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip \
        ffmpeg libgl1 libglib2.0-0 \
        ca-certificates gnupg wget \
    && rm -rf /var/lib/apt/lists/*

# Intel-Graphics-Repo (Arc) + Compute-Runtime: OpenCL-ICD, Level-Zero-Treiber + -Loader
RUN wget -qO - https://repositories.intel.com/gpu/intel-graphics.key \
        | gpg --dearmor -o /usr/share/keyrings/intel-graphics.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu noble unified" \
        > /etc/apt/sources.list.d/intel-gpu-noble.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        intel-opencl-icd libze-intel-gpu1 libze1 intel-ocloc clinfo \
        intel-media-va-driver-non-free vainfo \
    && rm -rf /var/lib/apt/lists/*

# Python-Abhängigkeiten in ein venv (Ubuntu 24.04 ist PEP-668 "externally managed")
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
# VAAPI (ffmpeg h264_vaapi) für die Wiedergabe-Fassung: Intel-Media-Treiber (iHD)
ENV LIBVA_DRIVER_NAME=iHD

WORKDIR /app
# CPU-torch ZUERST (ultralytics zieht sonst das grosse CUDA-torch; Inferenz laeuft
# ueber OpenVINO auf der Arc, nicht ueber torch) — spart mehrere GB im Image
RUN pip install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu
COPY web/requirements.txt /app/web/requirements.txt
RUN pip install --no-cache-dir -r /app/web/requirements.txt

COPY tracker_core.py events.py actions.py teams.py calib.py motion.py measure.py export_balldata.py \
     stitch.py ball.py postprocess.py metrics.py quality.py train_ball.py /app/
COPY web /app/web

ENV DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 8000

# 1 Worker (gemeinsamer Job-/Queue-/GPU-Scheduler-State) + Threads für parallele HTTP-Anfragen.
# Langer Timeout wegen großer Uploads; Analysen laufen ohnehin in Subprozessen/Threads.
CMD ["gunicorn", "--chdir", "/app/web", "-w", "1", "-k", "gthread", "--threads", "32", \
     "--timeout", "1800", "-b", "0.0.0.0:8000", "app:app"]
