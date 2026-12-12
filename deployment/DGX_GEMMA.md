# Gemma 4 E2B on DGX Spark

The dedicated Compose project runs `google/gemma-4-E2B-it` in vLLM on the
GB10 GPU and registers it with the FastAPI gateway under `chat`. It uses
an isolated SQLite volume, a persistent model cache, and a pinned model
revision. The gateway binds to `127.0.0.1:18000` by default. vLLM has no
published port. This profile serves text with a 4,096-token context.

Run from the repository root on the DGX. Docker Compose and a working
NVIDIA CDI device (`nvidia-ctk cdi list`) are required. Use `sudo` where
the DGX requires it for Docker access.

```sh
umask 077
test -f deployment/.env.dgx-gemma || printf 'LLM_PLATFORM_API_KEY=gw_%s\nVLLM_API_KEY=vllm_%s\n' \
  "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" > deployment/.env.dgx-gemma
sudo docker compose --env-file deployment/.env.dgx-gemma \
  -f deployment/compose.dgx-gemma.yaml up -d --build
```

Inspect status with `ps` or `logs -f vllm` using the same Compose arguments.
The initial image and model downloads can take considerable time. The gateway
applies migrations and registers Gemma after vLLM reports readiness.

From the DGX, verify a capability-only request through the gateway:

```sh
. deployment/.env.dgx-gemma
curl --fail-with-body --max-time 90 \
  -H "Authorization: Bearer $LLM_PLATFORM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"capability":"chat","messages":[{"role":"user","content":"What is 7 times 6?"}],"max_tokens":48,"temperature":0}' \
  http://127.0.0.1:18000/v1/chat/completions
```

For access from another machine, forward DGX loopback with SSH using
`ssh -N -L 18000:127.0.0.1:18000 USER@DGX_HOST` and use the same URL with
the gateway key. `docker compose stop` preserves the model and registry data.

Open `http://127.0.0.1:18000/ui/` through the tunnel and enter the gateway
key under **API access**. Deployments shows the registry and per-worker
in-flight counts. Playground pins an exact Ready deployment and inspects
request and response JSON. Escalation Lab compares two compatible deployments
or retries a backend failure on the secondary. With one Ready deployment,
only a primary run is available. The request table shows the latest 100
gateway events and exports the filtered selection as CSV. The console
does not store prompt or response text in telemetry.

[NVIDIA DGX Spark vLLM playbook](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/vllm/README.md)
