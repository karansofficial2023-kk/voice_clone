# One guide: Linux server with Blue UI, CosyVoice, Maya, and VoiceStudio

This is the single setup and update guide for an Ubuntu x86_64 NVIDIA GPU
server. The `voice_clone` Git repository supplies our Blue UI and
CosyVoice code. Official model downloads supply the model weights. The
VoiceStudio Docker image supplies VoiceStudio. Maya is installed from its
upstream public Git repository. Original voice reference files must be moved
separately if the same saved voices are needed.

**The Blue UI supports three selectable engines:** CosyVoice (including the
Dhee Pravega Indic model), Maya 2 Native, and VoiceStudio using OmniVoice.
VoiceStudio's own web UI is also available on port 3900 through a local tunnel.
On one 12 GB GPU, do not load all three at once; choose one active engine at a
time. A larger or multiple-GPU server needs a measured memory/load test before
running them together.

## 1. Prepare the server

1. Install an NVIDIA driver supported by the chosen model runtime. Confirm
   `nvidia-smi` shows the GPU.
2. Install Docker Engine and Compose plugin version 2.24 or newer using the
   [Docker Ubuntu guide](https://docs.docker.com/engine/install/ubuntu/).
3. Install and configure the [NVIDIA Container
   Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
   Restart Docker and confirm a GPU container can run `nvidia-smi`.
4. Provide adequate SSD space. VoiceStudio's first run downloads about 2.4 GB
   of weights. For this project's Maya-first setup, start with 100 GB free;
   use 150 GB or more when keeping both CosyVoice model directories and output.
   These are planning estimates, not model requirements.
5. Keep GPU service ports private. Arrange HTTPS and user authentication before
   letting other people use the Blue UI across the internet.

### Capacity to reserve

| Resource | Practical starting target | Basis and limit |
| --- | --- | --- |
| SSD free space for all three engines | 100 GB minimum; 150 GB preferred | Local CosyVoice2 and Dhee model folders total 9.58 GiB (4.52 + 5.06). A prior Maya trial measured about 6.8 GiB for its environment and 5.5 GiB for its Hugging Face cache. VoiceStudio first downloads about 2.4 GB of OmniVoice weights; its container image, Docker build layers, caches, logs, and generated output add more. Actual used space must be measured on the server. |
| System RAM | 32 GB recommended; 16 GB for a limited one-engine trial | Headroom for model loading, Docker, audio processing, and queued requests. This is a deployment recommendation, not a published minimum for the combined stack. |
| NVIDIA GPU memory (VRAM) | 12 GB for one active engine at a time; start with 24 GB for a multi-user Maya trial | Maya documents a 9.2 GB one-seat loading peak plus roughly 0.5 GB CUDA context. VoiceStudio's OmniVoice recommends at least 6 GB dedicated VRAM. The total VRAM needed to keep all three engines loaded together has not been measured; use separate GPUs or measure before enabling them concurrently. |

The saved reference recordings currently total only about 4 MB. At 24 kHz,
mono PCM16, generated WAV is about 2.9 MB per minute: 1,000 retained minutes
are about 2.9 GB before temporary copies. Put a retention limit on output.
These measurements and estimates are explained further in
[MAYA_LINUX_DEPLOYMENT_PLAN.md](MAYA_LINUX_DEPLOYMENT_PLAN.md), the
[Maya model card](https://huggingface.co/maya-research/maya2-native), and the
[VoiceStudio Docker guide](https://github.com/debpalash/VoiceStudio/blob/main/docs/install/docker.md).

## 2. Pull public code on the server

Check that `https://github.com/karansofficial2023-kk/voice_clone` opens while
signed out of GitHub. If it is private, either make the *code-only* repository
public or authenticate with a read-only deploy key. Clone it once:

```bash
git clone --recurse-submodules https://github.com/karansofficial2023-kk/voice_clone.git /opt/voice_clone
cd /opt/voice_clone
```

To pull future code changes:

```bash
cd /opt/voice_clone
git pull --ff-only
git submodule update --init --recursive
docker compose build
docker compose up -d --no-deps blue
```

That last command refreshes Blue; start only the desired engine below. On a
small GPU, stop the engines you are not using before generation. The
repository may contain older tracked MP3 references. Check its visibility and
contents before treating it
as a code-only public repository. Git history can retain previously committed
audio even after a later deletion.

## 3. Install the CosyVoice and Dhee model files

Build the current project image, then run its model downloader with a writable
mount. This downloads `CosyVoice2-0.5B` from ModelScope or Hugging Face and
`dhee-pravega-tts` from Hugging Face:

```bash
cd /opt/voice_clone
mkdir -p pretrained_models docker-logs
docker compose build
docker run --rm -v "$PWD/pretrained_models:/app/pretrained_models" \
  cosyvoice-custom:latest python /app/download_all_models.py
```

Check that both model directories now contain `llm.pt` and `flow.pt`. They are
mounted into the CosyVoice container read-only at runtime. You can instead
copy these two model directories from the Windows machine; do not copy its
Python environment.

## 4. Move the saved voice references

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
weights are downloaded by section 3. The Maya engine downloads its weights from
Hugging Face on first use.

Do not copy Windows virtual environments, `start_ui.bat`, `start_ui.ps1`,
temporary outputs, logs, or `evaluation/voicestudio/app` to Linux. Build Linux
Python environments or images. The Blue UI also imports `webui.py` and
CosyVoice modules when using Maya, so its existing Python dependencies remain
required until those imports are separated.

## 5. Run the CosyVoice + Blue UI Compose setup

After the two model directories and `Voices/` are in place:

```bash
cd /opt/voice_clone
mkdir -p docker-logs
docker compose build
docker compose up -d backend blue
docker compose ps
docker compose logs -f backend
```

The current `docker-compose.yml` starts CosyVoice on private host port 50000
and Blue UI on port 50001. When the backend health check passes, open
`http://SERVER_IP:50001/` from the trusted LAN. Test Neeraj, Tripti, and an
Indic saved voice with short text before allowing multiple users. Put HTTPS,
authentication, and request limits in front of 50001 for wider access. See
[DOCKER_DEPLOYMENT.md](DOCKER_DEPLOYMENT.md).

The Compose file starts CosyVoice by default. Maya is a separate native
installation below. VoiceStudio is an optional Compose profile. Blue receives
the configured URLs through environment variables.

## 6. Install and connect Maya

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
  --host 0.0.0.0 --port 8080 --max-seats 1 \
  --max-pending 5 --queue-deadline-ms 30000
```

Restrict port 8080 to the Docker host and trusted local network with the host
firewall; it has no built-in public authentication. Check
`curl http://127.0.0.1:8080/health` until `ready` is true. The existing
Maya route in `webui_blue.py` registers selected voices from `Voices/` when a
user generates audio; it does not require the local evaluation `voices.json`.
The Blue process already has the project dependencies in its Docker image.
To connect it to native Maya, add this line to `/opt/voice_clone/.env`:

```dotenv
MAYA_URL=http://host.docker.internal:8080
```

On a 12 GB GPU, stop CosyVoice with `docker compose stop backend` before
loading Maya. Then run `docker compose up -d --no-deps --force-recreate blue`.
The Maya option appears in Blue UI. Run Maya under a service manager after the
first native smoke test.
The container-to-host connection has not been verified on the target server;
check it with `docker compose exec blue python -c "import requests; print(requests.get('http://host.docker.internal:8080/health', timeout=5).text)"`.
Consult [MAYA_LINUX_DEPLOYMENT_PLAN.md](MAYA_LINUX_DEPLOYMENT_PLAN.md) before
production: Maya Docker wiring, authentication, durable jobs, and a five-user
load test are still outstanding. On a 12 GB GPU, stop the CosyVoice backend
before loading Maya unless measured memory use proves both fit.

## 7. Install and connect VoiceStudio (OmniVoice)

The [official VoiceStudio Docker image](https://github.com/debpalash/VoiceStudio/blob/main/docs/install/docker.md)
is included as an optional Compose service. Add to `/opt/voice_clone/.env`:

```dotenv
VOICESTUDIO_URL=http://voicestudio:3900
```

For **no-key access** within the server's Docker network, leave
`OMNIVOICE_API_KEY` unset. Blue UI sends the selected recording and its exact
transcript directly to VoiceStudio's `/generate` endpoint. This supports
cloning from Blue without creating a saved VoiceStudio profile. If you want to
use VoiceStudio's separate UI to create/manage profiles remotely, generate a
key with `openssl rand -hex 32`, save it, and set the same value as
`OMNIVOICE_API_KEY` in `.env`. Protect `.env` and never commit it to Git.

Start the profile and refresh Blue's environment:

```bash
cd /opt/voice_clone
docker compose stop backend
docker compose --profile voicestudio up -d voicestudio
docker compose up -d --no-deps --force-recreate blue
docker compose logs -f voicestudio
```

Stop the native Maya server first on a 12 GB GPU. The first OmniVoice
generation downloads its weights, about 2.4 GB in the official guide; or
install OmniVoice ahead of time in VoiceStudio's Model Catalogue, TTS tab.
VoiceStudio keeps its data in the `voicestudio-data` volume.
For the separate VoiceStudio UI, run
`ssh -L 3900:127.0.0.1:3900 USER@SERVER_IP` on your own computer, then open
`http://127.0.0.1:3900/`. In Blue UI choose **VoiceStudio** under Advanced
Settings. The short reference clip should be 3–10 seconds and its transcript
must match the exact spoken words. Choose the output language for the text.
Neutral delivery best preserves the reference; the Blue UI currently maps only
the whisper preset to a VoiceStudio style attribute. CosyVoice AI tags and Maya
tags are not sent to VoiceStudio.

If both `MAYA_URL` and `VOICESTUDIO_URL` are present in `.env`, all three
engines appear in Blue's dropdown. Availability still depends on which engine
service is running. On a 12 GB GPU, switch by stopping the current engine and
starting the next. With a sufficiently sized or multiple-GPU server, test
running several engines together before allowing users to switch freely.

The default OmniVoice weights are
[CC-BY-NC](https://huggingface.co/k2-fsa/OmniVoice). Check the model license
before commercial use. VoiceStudio's own UI and profiles remain separate from
Blue's saved `Voices/` library.

## 8. Verify all engines and update safely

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

Useful checks:

```bash
docker compose ps
docker compose logs --tail=100 backend blue
curl -f http://127.0.0.1:50000/config
curl -f http://127.0.0.1:8080/health
curl -f http://127.0.0.1:3900/health
nvidia-smi
```

Only check endpoints for services you started. Back up `Voices/`, `.env`, and
the `voicestudio-data` volume. The app image and original voice recordings are
separate. The original recordings are not contained in the current new-code
commit. A server administrator can inspect code in a container image, so a
container does not hide code from its host operator.
