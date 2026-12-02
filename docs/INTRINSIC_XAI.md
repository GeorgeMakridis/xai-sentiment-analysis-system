# BCPNN Intrinsic XAI (NERION methods)

The platform's other explanations (UC1 saliency, UC2 occlusion and LIME, UC3) are
**post-hoc**: they probe a model from outside. The BCPNN intrinsic methods developed by
NERION / KTH (BCPNNSim2.1, `intrinsic-nerion` and `uc2-explainability` branches) instead
read the explanation **from inside** a BCPNN: its weights, minicolumn activity and the
evidence each input unit contributes. They are packaged as the `bxai` service in the
`extra-brain-intrinsic` repository; this platform runs that service and shows it in the
dashboard.

## What it explains

| model | what it is | methods |
|---|---|---|
| `mnist` | handwritten digits, the teaching model | `receptive_field`, `class_evidence` |
| `uc1` | KTH terrain perception, 64×64 camera patch → terrain (5) and foothold (4) | `receptive_field`, `margin_reliability`, `class_evidence`, `whole_image` |
| `uc2` | KTH Value-at-Risk forecaster, 252 daily log returns → VaR 95/99 % | `explain_window` |

Every explanation comes with its headline numbers (`summary`), the data behind its figures,
identity checks (`checks`) and PNG figures in the D5.5 style.

## Run it

1. Build the image once from the `extra-brain-intrinsic` repo (or let Compose build it from
   `BXAI_SRC`): `cd ../extra-brain-intrinsic && docker compose build backend`.
2. Get the model volume folder (`xai-volume`, ~2.4 GB, shared on request because the models and
   data belong to the partners).
3. In `.env`:
   ```bash
   BXAI_API_URL=http://bxai:8000
   BXAI_VOLUME=/path/to/xai-volume
   ```
4. `docker compose --profile intrinsic up -d bxai dashboard`

Without step 3 the dashboard tab says "not configured" and nothing else changes.

### Memory

MNIST and UC1 need ~0.7 GB; UC2 adds ~2 GB once loaded (on its first call, ~25 s, or at
start with `BXAI_PRELOAD=uc2`). On a laptop running other stacks, serve only what you need:
`BXAI_MODELS=mnist,uc1`. The container limit is `BXAI_MEM_LIMIT` (default 6g); make sure Docker
Desktop's own memory setting leaves room for it.

### Sharing with AlphaVision

The service is published on host port `BXAI_PORT` (default **8010**, so it does not clash with
`xai_service` on 8000). AlphaVision's "Intrinsic XAI" button can use the same instance:
`BXAI_API_URL=http://host.docker.internal:8010` in AlphaVision's `.env`.

## Dashboard

**Per-Sample → 🧠 BCPNN — Intrinsic.** Pick a model and a method; the form is built from the
method's own schema (ids, hypercolumns, heads, ticker and end date). *Precomputed cases* loads
the D5.5 / write-up examples stored in the volume (instant). Live computations show a timer;
UC2 windows that are not precomputed take ~7–20 s and are polled automatically.

## Dashboard API (proxy)

The browser never calls `bxai` directly: the dashboard forwards with the API key, applies its
login (`@login_required`) and rewrites figure links. Module: `dashboard/intrinsic_xai.py`.

| method | path | forwards to |
|---|---|---|
| GET | `/api/xai/intrinsic/status` | `/health`, `/v1/models` |
| GET | `/api/xai/intrinsic/<model>/methods` | `/v1/models/<model>/methods` |
| GET | `/api/xai/intrinsic/<model>/inputs?kind=&offset=&limit=…` | `/v1/models/<model>/inputs` |
| GET | `/api/xai/intrinsic/<model>/inputs/<kind>/<id>/png` | input preview PNG |
| GET | `/api/xai/intrinsic/<model>/showcase` | precomputed cases |
| POST | `/api/xai/intrinsic/<model>/<method>` body `{input?, params?}` | `/v1/explain/<model>/<method>`; 200 explanation or 202 `{key, poll}` |
| GET | `/api/xai/intrinsic/explanations/<key>` | poll / fetch an explanation |
| GET | `/api/xai/intrinsic/explanations/<key>/figures/<name>.png` | figure PNG |

Examples of `input` / `params` per method:

```jsonc
// mnist · class_evidence
{"input": {"id": 8}}
// uc1 · class_evidence
{"input": {"patch": 46130}, "params": {"head": "terrain"}}
// uc1 · receptive_field (model level, no input)
{"params": {"hypercolumn": 0}}
// uc2 · explain_window
{"input": {"ticker": "AAPL", "end": "2020-03-31"}}
```

Errors keep bxai's shape `{"error": {"code", "message"}}` (`not_found`, `invalid_input`,
`busy`, `disabled`, `unauthorized`), plus `not_configured` and `unavailable` from the proxy.

## Settings

| variable | default | where | meaning |
|---|---|---|---|
| `BXAI_API_URL` | empty | dashboard | bxai base URL; empty disables the tab |
| `BXAI_API_KEY` | empty | both | sent as `X-API-Key` when set |
| `BXAI_WAIT_S` | 20 | both | seconds a POST waits before answering 202 |
| `BXAI_VOLUME` | `./shared_volume/xai-volume` | bxai | model volume folder (read-only) |
| `BXAI_SRC` | `../extra-brain-intrinsic` | build | repo to build the image from |
| `BXAI_MODELS` | `mnist,uc1,uc2` | bxai | models served |
| `BXAI_PORT` | 8010 | bxai | host port |
| `BXAI_MEM_LIMIT` | 6g | bxai | container memory limit |
