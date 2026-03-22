# vLLM Dashboard

Real-time browser dashboard for monitoring vLLM inference servers.

![Demo](demo.gif)

## What it does

Runs locally on your machine and polls a remote vLLM server's `/metrics` endpoint to display live charts, metric cards, and a latency breakdown table — all in a dark-themed browser UI.

## Metrics Covered

### Server Metrics (from vLLM `/metrics`)

| Metric | Type | Description |
|--------|------|-------------|
| Requests Running | Gauge | Requests currently being processed on GPU |
| Requests Waiting | Gauge | Requests queued, waiting for a slot |
| Prompt Tokens/sec | Rate | Input token processing throughput |
| Generation Tokens/sec | Rate | Output token generation throughput |
| Requests/sec | Rate | Request completion rate |
| KV Cache Usage % | Gauge | GPU KV cache memory utilization |
| Prefix Cache Hit Rate | Ratio | How often cached prompt prefixes are reused |
| TTFT (Time to First Token) | Histogram | p50 / p95 / p99 |
| TPOT (Time per Output Token) | Histogram | p50 / p95 / p99 |
| ITL (Inter-Token Latency) | Histogram | p50 / p95 / p99 |
| E2E (End-to-End Latency) | Histogram | p50 / p95 / p99 |

### Hardware Metrics (optional, from nvidia-smi)

| Metric | Description |
|--------|-------------|
| GPU Utilization % | SM (compute) utilization |
| GPU Memory | Used / Total VRAM |
| Memory Bandwidth % | Memory bus utilization |
| Temperature | GPU die temperature in °C |
| Power Draw | Current wattage vs TDP limit |
| SM Clock | Current vs max clock speed in MHz |

## Setup

### Install dependencies

```bash
cd vllm-dashboard
pip install -r requirements.txt
```

### Start the dashboard

```bash
python main.py --vllm-url http://<your-vllm-server>:8000
```

Open `http://127.0.0.1:8080` in your browser.

### Options

```
--vllm-url          vLLM server URL (required)
--gpu-metrics-url   GPU metrics server URL (optional)
--host              Dashboard bind host (default: 127.0.0.1)
--port              Dashboard port (default: 8080)
--poll-interval     Seconds between polls (default: 2.0)
```

### GPU metrics (optional)

If you want hardware metrics (GPU utilization, temperature, power, clock), copy `gpu_metrics_server.py` to your GPU machine and run it:

```bash
# On the remote GPU machine
python3 gpu_metrics_server.py &
```

Then pass it to the dashboard:

```bash
python main.py \
  --vllm-url http://<remote-ip>:8000 \
  --gpu-metrics-url http://<remote-ip>:9090
```

If not provided, the dashboard shows only server metrics — no errors.

## Features

- **Two-tab UI** — Server Metrics and Hardware Metrics
- **6 real-time charts** — request activity, token throughput, latency, cache utilization, GPU utilization, GPU power/clock
- **Latency breakdown table** — TTFT, TPOT, ITL, E2E at p50/p95/p99
- **CSV export** — download collected metrics with custom time range selection
- **Pause/Resume** — toggle live updates
- **ms/s toggle** — switch latency chart units
