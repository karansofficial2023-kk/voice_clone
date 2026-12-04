# CosyVoice Docker deployment

This deployment runs the customized project as two services:

- `backend`: GPU model server on internal port `50000`
- `blue`: user interface on port `50001`

The model directories and `Voices` are mounted at runtime and are not baked
into the image.

## Requirements

- Linux GPU server with NVIDIA driver and NVIDIA Container Toolkit
- NVIDIA GPU with at least 12 GB VRAM
- Docker Engine and Docker Compose v2
- `pretrained_models/CosyVoice2-0.5B`
- `pretrained_models/dhee-pravega-tts`
- `Voices`

## Start

```bash
mkdir -p docker-logs
docker compose build
docker compose up -d
docker compose ps
docker compose logs -f backend
```

The first backend startup can take several minutes while both models load.
The blue UI becomes available at `http://SERVER_IP:50001/` after the backend
health check passes.

## Stop/update

```bash
docker compose down
docker compose build --pull
docker compose up -d
```

Do not use `--standalone` for the blue UI in this deployment. The backend owns
the GPU models and the blue service connects to it over the Compose network.

## Security

Put HTTPS and authentication in front of port `50001`. Keep port `50000`
private. Do not expose Gradio directly to the public Internet without access
controls and request limits.
