FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app:/app/third_party/Matcha-TTS

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ffmpeg git git-lfs libsndfile1 libsox-dev sox wget \
    && rm -rf /var/lib/apt/lists/* \
    && git lfs install

RUN wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh \
    && bash /tmp/miniforge.sh -b -p /opt/conda \
    && rm /tmp/miniforge.sh

ENV PATH=/opt/conda/bin:/opt/conda/envs/cosyvoice/bin:$PATH

RUN conda create -y -n cosyvoice python=3.10 \
    && conda run -n cosyvoice conda install -y -c conda-forge pynini=2.1.5 \
    && conda clean -afy

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN conda run -n cosyvoice pip install \
        --extra-index-url https://download.pytorch.org/whl/cu121 \
        --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/ \
        -r /app/requirements.txt

COPY . /app
RUN chmod +x /app/docker/*.sh

EXPOSE 50000 50001
CMD ["/app/docker/backend.sh"]
