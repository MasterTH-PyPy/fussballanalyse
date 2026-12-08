# Fußballanalyse — Webinterface + GPU-Analyse (Intel Arc / OpenVINO), Debian-Basis
#
# Debian-stable (trixie) führt die Arc-Compute-Runtime nicht in 'main' — darum wird
# sie aus 'trixie-backports' installiert (OpenCL + Level Zero). Der Host (VM) liefert
# nur /dev/dri (Kernel-Treiber), die User-Space-Runtime bringt der Container selbst mit.
FROM python:3.12-slim-trixie

ENV DEBIAN_FRONTEND=noninteractive

# trixie-backports aktivieren (aktuelle Intel-Compute-Runtime)
RUN echo "deb http://deb.debian.org/debian trixie-backports main contrib non-free non-free-firmware" \
        > /etc/apt/sources.list.d/backports.list

# Grundpakete + Arc-Runtime (Level Zero + OpenCL) aus Backports
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 ca-certificates ocl-icd-libopencl1 \
    && apt-get install -y --no-install-recommends -t trixie-backports \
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
