#!/usr/bin/env python3
"""vLLM Dashboard — Real-time browser monitoring for vLLM inference servers.

Usage:
    python main.py --vllm-url http://136.115.0.61:8000
    python main.py --vllm-url http://136.115.0.61:8000 --port 8080 --poll-interval 3
"""

import argparse

import uvicorn

import server
from collector import VLLMCollector


def main():
    parser = argparse.ArgumentParser(
        description="vLLM Dashboard — real-time browser monitoring for vLLM inference servers",
    )
    parser.add_argument(
        "--vllm-url",
        required=True,
        help="Base URL of the vLLM server (e.g. http://136.115.0.61:8000)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Dashboard bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Dashboard port (default: 8080)")
    parser.add_argument(
        "--gpu-metrics-url",
        default=None,
        help="URL of the GPU metrics server (e.g. http://136.115.0.61:9090)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Seconds between metric polls (default: 2.0)",
    )
    args = parser.parse_args()

    server.collector = VLLMCollector(
        base_url=args.vllm_url,
        gpu_metrics_url=args.gpu_metrics_url,
        poll_interval=args.poll_interval,
    )

    print(f"\n  vLLM Dashboard")
    print(f"  Monitoring : {args.vllm_url}")
    if args.gpu_metrics_url:
        print(f"  GPU metrics: {args.gpu_metrics_url}")
    print(f"  Dashboard  : http://{args.host}:{args.port}")
    print(f"  Poll every : {args.poll_interval}s\n")

    uvicorn.run(server.app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
