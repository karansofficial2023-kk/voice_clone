# Voice Clone Studio Linux deployment plan — 4 December 2026

## Target

Serve the existing Blue UI with saved voices to 4–5 simultaneous users, with Maya as the primary Tamil/Indic/English engine. Keep CosyVoice optional. Run on a trusted Linux GPU host and expose only an authenticated HTTPS entry point. This is a plan, not a claim that the current Compose file deploys Maya.

## Current state

- Blue UI: `webui_blue.py`, port 50001. It calls Maya over `--maya_url`, port 8080, or CosyVoice over `--backend_url`, port 50000. `demo.queue(max_size=20, default_concurrency_limit=1)` currently serializes Blue requests.
- Maya server: `evaluation/maya2_native_source`, `python -m maya3.server`, currently tested with `--max-seats 1 --max-pending 5 --queue-deadline-ms 30000`. Saved references live in `Voices/` and `evaluation/maya2/voices.json`.
- `docker-compose.yml`, `docker/Dockerfile`, and `docker/blue.sh` currently define only CosyVoice backend plus Blue UI. `docker/blue.sh` does not pass `--maya_url`. Compose cannot run the currently used Maya route as written.
- `webui_blue.py` imports CosyVoice modules even in Maya mode. A Maya-only Blue image still needs the CosyVoice Python dependencies until this import path is separated.
- Generated Maya WAVs are stored in `evaluation/maya2/outputs`; there is no per-user durable job store or automatic retention policy. The current output is 24 kHz, mono, PCM16, approximately 2.88 MB per generated minute before caches or copies.

## Recommended first production configuration

| Resource | Initial target | Reason |
| --- | --- | --- |
| OS | Ubuntu 22.04 or 24.04 x86_64 | Maya targets Linux and Python 3.10–3.12. |
| GPU | NVIDIA 24 GB VRAM for 4–5 active generations | Comfortable headroom for a Maya 8-seat trial; actual throughput must be load-tested. A 12 GB GPU can run one seat and queue users. |
| RAM | 32 GB | Headroom for containers, model loading, audio, and jobs. |
| Disk | 100 GB SSD Maya-first; 150 GB or more if both CosyVoice weight sets and retained output are present | Measurements on this workstation: Maya venv about 6.8 GiB, Hugging Face cache about 5.5 GiB; CosyVoice2 and Dhee weights add about 9.7 GiB. Builds, logs, temp files, and retention need extra space. |
| Network | Private model network; HTTPS reverse proxy for users | Never publish port 8080 or 50000. |

The [Maya model card](https://huggingface.co/maya-research/maya2-native) reports a 9.2 GB single-seat loading peak plus about 0.5 GB CUDA context, and 10.9 GB loading peak for 8 seats under its test configuration. Those are allocator figures, not a guaranteed throughput or whole-server sizing result. Start with one seat, measure, then raise gradually.

## Build and rollout steps

1. **Freeze the tested build.** Record the current app revision, Python dependencies, Maya source revision, model revision, and SHA256 hashes for each saved reference and transcript. Preserve the original recordings unchanged. Make a small clean deployment bundle; exclude Downloads, evaluations, caches, secrets, and local logs.
2. **Prepare the host.** Install NVIDIA driver, Docker Engine/Compose, and NVIDIA Container Toolkit. Verify `nvidia-smi` on the host and inside a small GPU container. Confirm the driver supports CUDA 12.8 for Maya. See [NVIDIA installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
3. **Build separate services.** Add a Maya CUDA 12.8 image with `maya3[server]` in its own environment; pin versions. Add `maya` to Compose with a persistent Hugging Face cache and private `8080`. Update the Blue service to pass `--maya_url http://maya:8080`; keep Blue on an internal network and remove its public `50001:50001` binding once the reverse proxy is ready. The existing CosyVoice service remains a separate optional profile or GPU service.
4. **Mount data.** Mount `Voices/` read-only with the matching `.txt` files, Maya model cache, and separate writable volumes for generated output and job metadata. Download model weights on the server on first setup or prefetch into cache. Do not bake references, model weights, API keys, or output history into the application image.
5. **Add user-facing production controls.** Authenticate users; assign each job an ID and owner; persist status and chunks; limit text size and per-user queued jobs; keep outputs owner-scoped; set retention and disk quotas. Add an automatic check for silent/truncated files and text coverage alerts. Treat failed synthesis as a failed job, not a completed WAV.
6. **Scale the request path.** Keep the current serial Blue queue for the first smoke test. On a 24 GB GPU, test Maya `max_seats=2`, then 4 or 8 and raise Blue concurrency to match, using a bounded pending queue. Confirm no 503 overloads, voice cross-talk, GPU out-of-memory, missing endings, or severe latency at five simultaneous full-story requests. Only retain settings that pass.
7. **Expose one entry point.** Put Nginx/Caddy or an equivalent reverse proxy in front of Blue with HTTPS, authentication, upload/request limits, and timeouts suitable for long jobs. Publish only port 443. Keep Maya and CosyVoice on private container addresses. Log job ID, voice, duration, and errors without storing private user text in ordinary access logs.
8. **Acceptance test and cutover.** Check `/health` ready and Blue `/config`; generate the exact Tamil story with Rathi, Tripti, and an English voice; compare word coverage and speaker identity against the Windows baseline; run five simultaneous distinct requests; restart services during a long job and confirm retry/resume behavior; verify a user cannot view another user's output. Move users only after these checks pass.

## Deployment variants

- **Maya-first, one GPU:** simplest near-term service. CosyVoice is off or starts on demand. Good for initial release on one GPU.
- **Maya and CosyVoice together:** use a second GPU or measure combined GPU memory carefully. Model file sizes do not equal runtime VRAM; avoid assuming both fit because Maya alone works.
- **Private code image:** push a built image to a private registry and deploy the image digest so the server does not need a raw Git checkout. A host administrator can still extract code from an image that runs on that host. If code must be inaccessible to that host's operator, run the proprietary service on a trusted GPU host that you control.

## Storage and retention example

At 24 kHz PCM16 mono, 1,000 generated minutes produce roughly 2.9 GB of WAV files; temporary and Gradio copies can raise actual disk use. Keep a bounded output retention period, monitor free space, and use object storage if output history grows. Back up voice references, transcripts, job metadata, and deployment configuration. Generated outputs can be regenerated only if the exact model, seed, reference, and text remain available.

## What is not yet implemented

- Maya Docker service and updated Blue `--maya_url` wiring.
- Persistent multi-user job store, authentication, owner-scoped file access, and retention.
- Configurable Blue concurrency with a measured 4–5-user GPU profile.
- Robust chunking for a single punctuation-free span above Maya's 4,000-character API limit.

VoiceStudio is a useful workflow reference but is not part of this deployment plan. Its default OmniVoice weights are CC-BY-NC; the application code is AGPL-3.0. See [VoiceStudio license notice](https://github.com/debpalash/VoiceStudio/blob/main/LICENSE-NOTICE.md) and [OmniVoice model card](https://huggingface.co/k2-fsa/OmniVoice).
