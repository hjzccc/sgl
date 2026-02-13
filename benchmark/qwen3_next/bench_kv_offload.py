import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time


def parse_batch_sizes(value: str) -> list[int]:
    parts = [x.strip() for x in value.split(",") if x.strip()]
    if not parts:
        raise ValueError("--batch-sizes must not be empty")
    batch_sizes = [int(x) for x in parts]
    if any(x <= 0 for x in batch_sizes):
        raise ValueError("all batch sizes must be positive")
    return batch_sizes


def detect_oom(output: str) -> bool:
    text = output.lower()
    needles = [
        "out of memory",
        "cuda out of memory",
        "cuda error: out of memory",
        "memoryerror",
        "alloc failed",
    ]
    return any(n in text for n in needles)


class GPUMemoryMonitor:
    def __init__(self, tp_size: int, interval_s: float = 0.2):
        self.tp_size: int = tp_size
        self.interval_s: float = interval_s
        self.stop_event: threading.Event = threading.Event()
        self.thread: threading.Thread | None = None
        self.peak_single_mib: int = 0
        self.peak_total_mib: int = 0

    def _query_memory_used(self) -> list[int] | None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        except FileNotFoundError:
            return None
        if proc.returncode != 0:
            return None
        lines = [x.strip() for x in proc.stdout.splitlines() if x.strip()]
        if not lines:
            return None
        try:
            values = [int(x) for x in lines]
        except ValueError:
            return None
        return values

    def _run(self) -> None:
        while not self.stop_event.is_set():
            values = self._query_memory_used()
            if values:
                selected = values[: self.tp_size]
                if selected:
                    self.peak_single_mib = max(self.peak_single_mib, max(selected))
                    self.peak_total_mib = max(self.peak_total_mib, sum(selected))
            _ = self.stop_event.wait(self.interval_s)

    def start(self) -> None:
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)


def _read_last_jsonl(path: str) -> dict[str, object] | None:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        rows = [x.strip() for x in f if x.strip()]
    if not rows:
        return None
    try:
        loaded_obj: object = json.loads(rows[-1])
        if isinstance(loaded_obj, dict):
            return {str(k): v for k, v in loaded_obj.items()}
        return None
    except json.JSONDecodeError:
        return None


def run_one(
    model_path: str,
    tp_size: int,
    batch_size: int,
    input_len: int,
    output_len: int,
    load_format: str,
    enable_offload: bool,
) -> dict[str, object]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl") as f:
        result_file = f.name

    cmd = [
        sys.executable,
        "-m",
        "sglang.bench_one_batch",
        "--model-path",
        model_path,
        "--tp-size",
        str(tp_size),
        "--batch-size",
        str(batch_size),
        "--input-len",
        str(input_len),
        "--output-len",
        str(output_len),
        "--load-format",
        load_format,
        "--result-filename",
        result_file,
    ]
    if enable_offload:
        cmd.append("--enable-kv-cache-offloading")

    monitor = GPUMemoryMonitor(tp_size=tp_size)
    monitor.start()
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - start
    monitor.stop()

    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    result_json = _read_last_jsonl(result_file)
    os.unlink(result_file)

    ret: dict[str, object] = {
        "batch_size": batch_size,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "peak_single_mib": monitor.peak_single_mib,
        "peak_total_mib": monitor.peak_total_mib,
    }

    if proc.returncode != 0:
        ret["status"] = "oom" if detect_oom(output) else "error"
        ret["error"] = "\n".join(output.strip().splitlines()[-8:])
        return ret

    if not result_json:
        ret["status"] = "error"
        ret["error"] = "bench_one_batch succeeded but no JSON result was produced"
        return ret

    ret["status"] = "ok"
    decode_lat = result_json.get("median_decode_latency")
    decode_tps = result_json.get("median_decode_throughput")
    prefill_lat = result_json.get("prefill_latency")
    if isinstance(decode_lat, (int, float)):
        ret["decode_latency_s_per_token"] = float(decode_lat)
    if isinstance(decode_tps, (int, float)):
        ret["decode_throughput_tokens_per_s"] = float(decode_tps)
    if isinstance(prefill_lat, (int, float)):
        ret["prefill_latency_s"] = float(prefill_lat)
    return ret


def fmt_num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def fmt_result_cell(
    result: dict[str, object] | None,
    field: str,
    scale: float = 1.0,
    digits: int = 2,
) -> str:
    if not result:
        return "-"
    status = result.get("status")
    if status != "ok":
        if isinstance(status, str):
            return status.upper()
        return "ERROR"
    value = result.get(field)
    if value is None:
        return "-"
    if not isinstance(value, (int, float)):
        return "-"
    return f"{value * scale:.{digits}f}"


def render_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _line(parts: list[str]) -> str:
        return " | ".join(parts[i].ljust(widths[i]) for i in range(len(parts)))

    sep = "-+-".join("-" * w for w in widths)
    out = [_line(headers), sep]
    out.extend(_line(row) for row in rows)
    return "\n".join(out)


def run_config(
    name: str,
    model_path: str,
    tp_size: int,
    batch_sizes: list[int],
    input_len: int,
    output_len: int,
    load_format: str,
    enable_offload: bool,
) -> dict[int, dict[str, object]]:
    print(f"\n=== {name} ===")
    results: dict[int, dict[str, object]] = {}
    for bs in batch_sizes:
        print(f"Running batch_size={bs} ...", flush=True)
        result = run_one(
            model_path=model_path,
            tp_size=tp_size,
            batch_size=bs,
            input_len=input_len,
            output_len=output_len,
            load_format=load_format,
            enable_offload=enable_offload,
        )
        results[bs] = result
        if result["status"] == "ok":
            decode_lat = result.get("decode_latency_s_per_token")
            decode_tps = result.get("decode_throughput_tokens_per_s")
            peak_single = result.get("peak_single_mib")
            if not isinstance(decode_lat, (int, float)):
                decode_lat = 0.0
            if not isinstance(decode_tps, (int, float)):
                decode_tps = 0.0
            if not isinstance(peak_single, int):
                peak_single = 0
            print(
                f"  ok lat={(decode_lat * 1000.0):.2f}ms tps={decode_tps:.2f} "
                f"peak_gpu={peak_single}MiB"
            )
            continue

        print(f"  {result['status']} at batch_size={bs}")
        if result["status"] == "oom":
            break
    return results


def summarize_max_batch(results: dict[int, dict[str, object]]) -> int:
    ok = [bs for bs, r in results.items() if r.get("status") == "ok"]
    return max(ok) if ok else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument(
        "--model-path",
        type=str,
        default="Qwen/Qwen3-Next-80B-A3B-Instruct",
    )
    _ = parser.add_argument("--tp-size", type=int, default=4)
    _ = parser.add_argument("--batch-sizes", type=str, default="1,2,4,8,16,32,64")
    _ = parser.add_argument("--input-len", type=int, default=2048)
    _ = parser.add_argument("--output-len", type=int, default=128)
    _ = parser.add_argument("--load-format", type=str, default="dummy")
    parsed = parser.parse_args()
    model_path = str(getattr(parsed, "model_path"))
    tp_size = int(getattr(parsed, "tp_size"))
    batch_sizes = parse_batch_sizes(str(getattr(parsed, "batch_sizes")))
    input_len = int(getattr(parsed, "input_len"))
    output_len = int(getattr(parsed, "output_len"))
    load_format = str(getattr(parsed, "load_format"))

    baseline_results = run_config(
        name="Baseline (no offloading)",
        model_path=model_path,
        tp_size=tp_size,
        batch_sizes=batch_sizes,
        input_len=input_len,
        output_len=output_len,
        load_format=load_format,
        enable_offload=False,
    )

    offload_results = run_config(
        name="KV offloading (--enable-kv-cache-offloading)",
        model_path=model_path,
        tp_size=tp_size,
        batch_sizes=batch_sizes,
        input_len=input_len,
        output_len=output_len,
        load_format=load_format,
        enable_offload=True,
    )

    rows: list[list[str]] = []
    for bs in batch_sizes:
        base = baseline_results.get(bs)
        off = offload_results.get(bs)
        rows.append(
            [
                str(bs),
                fmt_result_cell(base, "decode_latency_s_per_token", scale=1000.0),
                fmt_result_cell(base, "decode_throughput_tokens_per_s"),
                str(base.get("peak_single_mib", "-")) if base else "-",
                fmt_result_cell(off, "decode_latency_s_per_token", scale=1000.0),
                fmt_result_cell(off, "decode_throughput_tokens_per_s"),
                str(off.get("peak_single_mib", "-")) if off else "-",
            ]
        )

    print("\n=== Comparison ===")
    print(
        render_table(
            headers=[
                "batch",
                "base_decode_ms/token",
                "base_decode_tok/s",
                "base_peak_gpu_mib",
                "offload_decode_ms/token",
                "offload_decode_tok/s",
                "offload_peak_gpu_mib",
            ],
            rows=rows,
        )
    )

    base_max = summarize_max_batch(baseline_results)
    offload_max = summarize_max_batch(offload_results)
    print("\n=== Max Batch Size ===")
    print(f"baseline: {base_max}")
    print(f"offload : {offload_max}")
    if base_max > 0:
        print(f"offload/baseline max batch ratio: {fmt_num(offload_max / base_max)}x")

    failed: list[tuple[str, int, str]] = []
    for name, results in [
        ("baseline", baseline_results),
        ("offload", offload_results),
    ]:
        for bs, result in results.items():
            if result.get("status") == "error":
                err = result.get("error", "")
                failed.append((name, bs, err if isinstance(err, str) else str(err)))
    if failed:
        print("\n=== Errors ===")
        for name, bs, err in failed:
            print(f"[{name}] batch={bs}\n{err}\n")


if __name__ == "__main__":
    main()
