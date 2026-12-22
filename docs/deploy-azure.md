# Deploying DurableAgent on Azure Free Tier

This guide deploys DurableAgent using Azure CLI (`az`) with Azure's free-tier offerings and GitHub Container Registry (`ghcr.io`) for image hosting.

## Target Architecture & Free-Tier Limits

| Component | Service | Free Allowance (verify current Azure pricing before deploying) |
| --- | --- | --- |
| Database | Azure Database for PostgreSQL Flexible Server | **Azure Free Account (12 months)**: `Standard_B1ms` (1 vCore, 2 GiB RAM), 750 hrs/mo, ≤32 GB data storage, ≤32 GB backup storage, High Availability **disabled** (`35` max user connections) |
| API & Worker | Azure Container Apps (Consumption plan) | **Monthly free grant**: `180,000` vCPU-s, `360,000` GiB-s, `2,000,000` HTTP requests per subscription |
| Container Registry | GitHub Container Registry (`ghcr.io`) | Free for public images (avoids Azure Container Registry monthly cost) |
| LLM Gateway | External OpenAI-compatible endpoint | Bring your own gateway URL and API key (Azure OpenAI, OpenAI, LiteLLM, etc.) |

> **Important billing note on always-on workers**: A single worker replica running 24/7 at `0.25 vCPU` consumes `0.25 × 2,592,000 = 648,000 vCPU-s/month`, which **exceeds** the `180,000 vCPU-s/month` free grant. To stay inside the free grant:
> - Keep the **API** app at `--min-replicas 0 --max-replicas 1` (scales to zero when idle).
> - Run the **Worker** either with a low scale/on-demand schedule (e.g., Azure Container Apps Job or manually scaled `min-replicas 0` / `1` while testing), or budget for the overage / Azure Free Account credit if running 24/7.

> **Connection limit note**: `Standard_B1ms` allows **35 user connections** (15 of 50 are reserved by Azure). With SQLAlchemy's default pool (`pool_size=5`, `max_overflow=10`), keep total API + worker replicas modest (e.g., 1 API + 1 worker) or add connection pooling (`PgBouncer` built into Flexible Server on supported SKUs, or lower SQLAlchemy pool sizes if you scale replicas out).

## Prerequisites

- Azure CLI (`az`) logged in (`az login`)
- Docker with Buildx
- A public GHCR image (or another registry Azure Container Apps can pull from)
- An OpenAI-compatible LLM Gateway base URL and API key

## 1. Set Variables

```bash
export LOCATION="centralindia"        # Pick a region where Standard_B1ms free tier is available
export RG="rg-durableagent"
export PG_SERVER="durableagent-pg-$RANDOM"
export PG_USER="durableagent"
export PG_PASS="ReplaceWithStrongPassword!23"
export PG_DB="durableagent"
export ACA_ENV="env-durableagent"
export IMAGE="ghcr.io/<your-github-username>/durableagent:latest"
export LLM_BASE_URL="https://your-llm-gateway.example.com/v1"
export LLM_API_KEY="replace-with-your-gateway-key"
export LLM_MODEL="gpt-4o-mini"
```

## 2. Build and Push the Production Image

The default final stage of `Dockerfile` is `runtime` (non-root `appuser`, minimal image without `pytest`, `ruff`, or `tests/`).

```bash
docker build -t "$IMAGE" .
docker push "$IMAGE"
```

## 3. Create Resource Group & Free-Tier PostgreSQL Flexible Server

```bash
az group create --name "$RG" --location "$LOCATION"

az postgres flexible-server create \
  --resource-group "$RG" \
  --name "$PG_SERVER" \
  --location "$LOCATION" \
  --admin-user "$PG_USER" \
  --admin-password "$PG_PASS" \
  --sku-name Standard_B1ms \
  --tier Burstable \
  --storage-size 32 \
  --version 16 \
  --high-availability Disabled \
  --public-access 0.0.0.0

az postgres flexible-server db create \
  --resource-group "$RG" \
  --server-name "$PG_SERVER" \
  --database-name "$PG_DB"
```

Build the TLS-enforced connection string:

```bash
export DATABASE_URL="postgresql+psycopg://${PG_USER}:${PG_PASS}@${PG_SERVER}.postgres.database.azure.com:5432/${PG_DB}?sslmode=require"
```

*(URL-encode special characters in `PG_PASS` if needed.)*

## 4. Create the Container Apps Environment & Deploy the API

```bash
az containerapp env create \
  --name "$ACA_ENV" \
  --resource-group "$RG" \
  --location "$LOCATION"

az containerapp create \
  --name durableagent-api \
  --resource-group "$RG" \
  --environment "$ACA_ENV" \
  --image "$IMAGE" \
  --target-port 8080 \
  --ingress external \
  --cpu 0.25 --memory 0.5Gi \
  --min-replicas 0 --max-replicas 1 \
  --secrets \
    database-url="$DATABASE_URL" \
    llm-api-key="$LLM_API_KEY" \
  --env-vars \
    DATABASE_URL=secretref:database-url \
    LLM_BASE_URL="$LLM_BASE_URL" \
    LLM_API_KEY=secretref:llm-api-key \
    LLM_MODEL="$LLM_MODEL" \
    APP_ENV=production \
    OTEL_EXPORTER=none \
  --command sh \
  --args "-c" "alembic upgrade head && exec uvicorn durableagent.main:app --host 0.0.0.0 --port \${PORT:-8080}"
```

Note: Running `alembic upgrade head` on startup works cleanly with `--max-replicas 1`. If you scale API replicas above 1, run migrations in a separate one-off Container Apps Job before updating the app image.

## 5. Deploy the Worker

For a **cost-conscious free-tier setup**, deploy the worker as a manual/scheduled app (scale `min-replicas 1` only while testing, or `0` when idle):

```bash
az containerapp create \
  --name durableagent-worker \
  --resource-group "$RG" \
  --environment "$ACA_ENV" \
  --image "$IMAGE" \
  --cpu 0.25 --memory 0.5Gi \
  --min-replicas 0 --max-replicas 1 \
  --secrets \
    database-url="$DATABASE_URL" \
    llm-api-key="$LLM_API_KEY" \
  --env-vars \
    DATABASE_URL=secretref:database-url \
    LLM_BASE_URL="$LLM_BASE_URL" \
    LLM_API_KEY=secretref:llm-api-key \
    LLM_MODEL="$LLM_MODEL" \
    WORKER_POLL_INTERVAL_SECONDS=1.0 \
    WORKER_LEASE_SECONDS=30 \
    WORKER_HEARTBEAT_INTERVAL_SECONDS=5 \
    APP_ENV=production \
    OTEL_EXPORTER=none \
  --command python \
  --args "-m" "durableagent.worker"
```

Activate the worker when processing runs:

```bash
az containerapp update --name durableagent-worker --resource-group "$RG" --min-replicas 1 --max-replicas 1
# Scale back to 0 when idle:
az containerapp update --name durableagent-worker --resource-group "$RG" --min-replicas 0 --max-replicas 1
```

## 6. Verify Deployment

```bash
API_URL="https://$(az containerapp show --name durableagent-api --resource-group "$RG" --query properties.configuration.ingress.fqdn -o tsv)"

curl -sf "${API_URL}/health"
curl -sf "${API_URL}/ready"
curl -sf "${API_URL}/metrics" | head -n 20
echo "UI: ${API_URL}/ui"
```

## 7. Security Checklist

- Keep `DATABASE_URL` and `LLM_API_KEY` in Container Apps **secrets** (`secretref:...`), never plain env vars.
- Keep `sslmode=require` on the PostgreSQL URL.
- Restrict `WEB_FETCH_ALLOWLIST` explicitly if enabling `web_fetch` (empty by default denies all outbound hosts).
- Tighten PostgreSQL firewall rules to known egress IPs if you do not need `--public-access 0.0.0.0`.
- Remember the built-in `send_email` tool is a mock; replace it before production use.

## 8. Clean Up

Delete the resource group to remove all provisioned Azure resources:

```bash
az group delete --name "$RG" --yes --no-wait
```
