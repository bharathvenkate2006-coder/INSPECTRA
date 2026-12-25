# Training computer with an NVIDIA GPU.
#   docker build -f cloud/Dockerfile -t inspectra-train .
#   docker run --gpus all --shm-size 4g -e INSPECTRA_S3_KEY -e INSPECTRA_S3_SECRET -v inspectra-data:/app/data inspectra-train bare --watch
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-train.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-train.txt
COPY inspectra inspectra
COPY training training
COPY config config
ENTRYPOINT ["sh", "-c", "[ -d data/raw/assembly ] || training/download_data.sh; exec python -m training.cloud_job \"$0\" \"$@\""]
