# `deployment/` — Deployment Artifacts

Contains Docker and deployment-related files for containerizing and deploying the platform.

---

## Files

### `Dockerfile.gateway`

Dockerfile for building the FastAPI gateway container image.

- **Base Image:** Python slim
- **Copies:** Platform source code and dependencies
- **Exposes:** The gateway port (default 8000)
- **Entrypoint:** Runs the FastAPI gateway application via `uvicorn`

---

## Usage

```bash
# Build the gateway image
docker build -f deployment/Dockerfile.gateway -t foundation-ai-gateway .

# Run the gateway container
docker run --rm -p 8000:8000 \
  -e LLM_PLATFORM_API_KEY="$(openssl rand -hex 32)" \
  -e LLM_PLATFORM__GATEWAY__HOST=0.0.0.0 \
  foundation-ai-gateway
```

The gateway can also be run with the root `docker-compose.yml`. Copy
`.env.example` to `.env`, generate unique gateway and vLLM API keys, and enable
the `cuda` profile when the local Docker host supports NVIDIA GPUs. TLS, rate
limiting, and user-level authorization must be supplied by an upstream proxy.
