"""Run the isolated R8 benchmark with device-wide NVIDIA telemetry."""
import statistics
import subprocess
import tempfile
from pathlib import Path

QUERY = ["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits"]
FIELDS = "clocks.sm,clocks.mem,memory.used,utilization.gpu,memory.free"


def query(fields):
    return subprocess.check_output([*QUERY, "--query-gpu=" + fields], text=True).strip()


def bench(name):
    before, free = map(int, query("memory.used,memory.free").split(","))
    if free < 4096:
        raise RuntimeError("Insufficient free VRAM for an isolated run")
    with tempfile.TemporaryFile(mode="w+t") as samples:
        monitor = subprocess.Popen([*QUERY, "--query-gpu=" + FIELDS, "-lms", "200"], stdout=samples)
        try:
            subprocess.run([Path("output/bench_runner.exe"), Path("output/models") / name], check=True)
        finally:
            monitor.terminate()
            monitor.wait()
        samples.seek(0)
        rows = [tuple(map(int, line.split(","))) for line in samples if line.count(",") == 4 and line.endswith("\n")]
    active = [row for row in rows if row[3] >= 50]
    print("SM/memory MHz median when GPU >=50% busy", [statistics.median(col) for col in list(zip(*active))[:2]])
    peak_row = max(rows, key=lambda row: row[2])
    peak = peak_row[2]
    print("Device free MiB before, at peak:", free, peak_row[4])
    print("Device MiB before, peak, delta:", before, peak, peak-before, "samples", len(rows), flush=True)


if __name__ == "__main__":
    print(query("name,driver_version,memory.total"), flush=True)
    bench("qwen2.5-0.5b-instruct-q8_0.gguf")
    bench("smollm2-135m")
