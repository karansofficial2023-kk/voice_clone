# Linux server setup: VoiceStudio and Voice Clone Studio

This is a deployment checklist for an Ubuntu x86_64 NVIDIA GPU server. It
distinguishes the separate VoiceStudio app from this repository's Blue UI.
Installing VoiceStudio alone does **not** install the Blue UI, Maya, or this
project's CosyVoice customizations. Work through one engine at a time on a
single GPU, especially when it has 12 GB VRAM.

## 1. Prepare the server

1. Install an NVIDIA driver supported by the chosen model runtime. Confirm
   `nvidia-smi` shows the GPU.
2. Install Docker Engine and the Compose plugin using the [Docker Ubuntu
   guide](https://docs.docker.com/engine/install/ubuntu/).
3. Install and configure the [NVIDIA Container
   Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
   Restart Docker and confirm a GPU container can run `nvidia-smi`.
4. Provide adequate SSD space. VoiceStudio's first run downloads about 2.4 GB
   of weights. For this project's Maya-first setup, start with 100 GB free;
   use 150 GB or more when keeping both CosyVoice model directories and output.
   These are planning estimates, not model requirements.
5. Keep GPU service ports private. Arrange HTTPS and user authentication before
   letting other people use the Blue UI across the internet.

## 2. Install VoiceStudio alone (optional, separate UI)

The [official VoiceStudio Docker guide](https://github.com/debpalash/VoiceStudio/blob/main/docs/install/docker.md)
publishes `ghcr.io/debpalash/voicestudio:stable`. Generate a long random key
with `openssl rand -hex 32`, save it in a password manager, then set it in the
shell that starts the container:

```bash
export OMNIVOICE_API_KEY='PASTE_YOUR_SAVED_KEY_HERE'
docker run -d --name omnivoice --restart unless-stopped --gpus all \
  -p 127.0.0.1:3900:3900 \
  -e OMNIVOICE_API_KEY="$OMNIVOICE_API_KEY" \
  -e OMNIVOICE_DATA_DIR=/app/omnivoice_data \
  -v omnivoice-data:/app/omnivoice_data \
  ghcr.io/debpalash/voicestudio:stable
docker logs -f omnivoice
```

For a first remote test, tunnel from your own computer with
`ssh -L 3900:127.0.0.1:3900 USER@SERVER_IP`, then open
`http://127.0.0.1:3900`. To allow office-LAN browsers, change the Docker port
mapping to `-p 0.0.0.0:3900:3900`, restrict the host firewall to that LAN, and
keep the API key. Do not expose an unauthenticated instance to the internet.

The default OmniVoice model weights are [CC-BY-NC](https://huggingface.co/k2-fsa/OmniVoice).
Choose model weights licensed for the intended use before commercial
deployment. VoiceStudio's profile data lives in the `omnivoice-data` volume;
back it up. This app is independent of ports 50000, 50001, and 8080.

## 3. Transfer the Blue UI project

The Git remote for this project is `voice_clone`. On a server that you control,
clone it with submodules:

```bash
git clone --recurse-submodules https://github.com/karansofficial2023-kk/voice_clone.git /opt/voice_clone
cd /opt/voice_clone
```

If the repo is private, authenticate Git on the server with a read-only deploy
key or use a private container image instead. A server administrator can inspect
code inside a container image, so an image does not make the code secret from
that administrator.

Transfer separately, with a secure file-copy method:

| Asset | Needed for | Destination relative to `/opt/voice_clone` |
| --- | --- | --- |
| Each chosen reference recording and matching `.txt` transcript | Saved voices in Blue UI | `Voices/` |
| `CosyVoice2-0.5B` model files | CosyVoice English/multilingual | `pretrained_models/CosyVoice2-0.5B/` |
| `dhee-pravega-tts` model files | CosyVoice Indic route | `pretrained_models/dhee-pravega-tts/` |
| Maya weights and codec/speaker caches | Maya engine | Persistent Hugging Face cache on server |

For saved voices, the recording and transcript must share the same base name,
for example `Voices/Tamil - Rathi.wav` and `Voices/Tamil - Rathi.txt`. Preserve
the original recordings and their exact transcripts. The current Git commit
does not contain the newer WAV references, so copying the `Voices/` directory
from the Windows workstation is required for the same voice choices. Model
weights can instead be downloaded on the server: `python download_all_models.py`
after installing this project's Python dependencies. The Maya engine downloads
its weights from Hugging Face on first use.

Do not copy Windows virtual environments, `start_ui.bat`, `start_ui.ps1`,
temporary outputs, logs, or `evaluation/voicestudio/app` to Linux. Build Linux
Python environments or images. The Blue UI also imports `webui.py` and
CosyVoice modules when using Maya, so its existing Python dependencies remain
required until those imports are separated.

## 4. Run the current CosyVoice + Blue UI Compose setup

After the two model directories and `Voices/` are in place:

```bash
cd /opt/voice_clone
mkdir -p docker-logs
docker compose build
docker compose up -d
docker compose ps
docker compose logs -f backend
```

The current `docker-compose.yml` starts CosyVoice on private host port 50000
and Blue UI on port 50001. When the backend health check passes, open
`http://SERVER_IP:50001/` from the trusted LAN. Test Neeraj, Tripti, and an
Indic saved voice with short text before allowing multiple users. Put HTTPS,
authentication, and request limits in front of 50001 for wider access. See
[DOCKER_DEPLOYMENT.md](DOCKER_DEPLOYMENT.md).

**Current limitation:** This Compose file does not start Maya or pass a
`--maya_url` to Blue UI. Do not expect the Maya engine option to work from that
Compose deployment alone.

## 5. Maya deployment path

For a Maya-first trial, install the upstream
[Maya engine](https://github.com/MayaResearch/maya2-native) on the Linux host
with Python 3.10–3.12 and its CUDA 12.8 requirements. Record or pin the tested
upstream revision. Follow its README for the Python environment:

```bash
git clone https://github.com/MayaResearch/maya2-native.git /opt/maya2-native
cd /opt/maya2-native
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[server]' --extra-index-url https://download.pytorch.org/whl/cu128
```

Run its HTTP server on host port 8080 with one seat initially. Keep that port
private. Blue UI must be started with `--maya_url` pointing to this server and
the matching `Voices/` directory visible to Blue:

```bash
python -m maya3.server --ckpt maya-research/maya2-native \
  --host 127.0.0.1 --port 8080 --max-seats 1 \
  --max-pending 5 --queue-deadline-ms 30000
```

Check `curl http://127.0.0.1:8080/health` until `ready` is true. The existing
Maya route in `webui_blue.py` registers selected voices from `Voices/` when a
user generates audio; it does not require the local evaluation `voices.json`.
The Blue process still needs the current project's dependencies installed.
Create a separate Python 3.10 environment for it, install `pynini=2.1.5`
from conda-forge, then `pip install -r requirements.txt` from this repository.
On a Maya-only trial, the CosyVoice weights are not needed by Blue, though its
Python imports currently require CosyVoice dependencies. Start it with:

```bash
cd /opt/voice_clone
export PYTHONPATH=/opt/voice_clone:/opt/voice_clone/third_party/Matcha-TTS
python webui_blue.py --port 50001 \
  --backend_url http://127.0.0.1:50000 \
  --maya_url http://127.0.0.1:8080
```

Use the Blue Python environment for the last command. The Maya and Blue
commands should run as supervised services for deployment, rather than open
shells. Do a native smoke test first; this Maya-first setup has not been
verified on the target Linux server.
Consult [MAYA_LINUX_DEPLOYMENT_PLAN.md](MAYA_LINUX_DEPLOYMENT_PLAN.md) before
production: Maya Docker wiring, authentication, durable jobs, and a five-user
load test are still outstanding. On a 12 GB GPU, stop the CosyVoice backend
before loading Maya unless measured memory use proves both fit.

## 6. Acceptance checks before multi-user use

1. Verify the server's GPU is visible to the chosen engine and its health
   endpoint is ready.
2. Open Blue UI from a second computer and synthesize a short known script
   with each saved voice. Confirm the chosen voice and transcript match.
3. Generate the exact Tamil story used in prior testing; listen for omitted
   words, English intrusions, and the ending.
4. Test 4–5 simultaneous requests with different voices and texts. Record
   latency, overload responses, GPU memory, and audio coverage.
5. Back up reference files, transcripts, profiles, and configuration; set
   limits for generated audio and logs before production.

The current Blue UI serializes requests with a queue limit of 20 and concurrency
of one. Its ability to queue users is not proof of five simultaneous GPU
generations. Do not raise concurrency without a measured load test.
