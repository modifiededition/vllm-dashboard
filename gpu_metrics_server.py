"""Lightweight HTTP server that exposes nvidia-smi metrics as JSON on port 9090."""

import json
import subprocess
import time
from http.server import HTTPServer, BaseHTTPRequestHandler

QUERY = (
    "utilization.gpu,utilization.memory,memory.used,memory.total,"
    "temperature.gpu,power.draw,power.limit,clocks.current.sm,"
    "clocks.max.sm,fan.speed,name,pci.bus_id"
)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            result = subprocess.run(
                ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            parts = [x.strip() for x in result.stdout.strip().split(",")]
            data = {
                "gpu_utilization": float(parts[0]),
                "memory_utilization": float(parts[1]),
                "memory_used_mb": float(parts[2]),
                "memory_total_mb": float(parts[3]),
                "temperature_c": float(parts[4]),
                "power_draw_w": float(parts[5]),
                "power_limit_w": float(parts[6]),
                "sm_clock_mhz": float(parts[7]),
                "sm_clock_max_mhz": float(parts[8]),
                "fan_speed": parts[9],
                "gpu_name": parts[10],
                "pci_bus_id": parts[11],
                "timestamp": time.time(),
            }
        except Exception as e:
            data = {"error": str(e)}

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    print("GPU metrics server running on :9090")
    HTTPServer(("0.0.0.0", 9090), Handler).serve_forever()
