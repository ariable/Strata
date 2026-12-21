#!/usr/bin/env python3
"""Self-contained RTX 3090 Prefill/Decode benchmark for Strata glimmer15 (official INT4 + DFlash-2)."""
import argparse
import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def nvidia_mem():
    base_cmd = ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"]
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    cmds = []
    if vis:
        first_dev = vis.split(",")[0].strip()
        if first_dev:
            cmds.append(["nvidia-smi", "-i", first_dev, "--query-gpu=name,memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"])
    cmds.append(base_cmd)
    for cmd in cmds:
        try:
            out = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            return {"gpu": parts[0], "used_mib": int(parts[1]), "free_mib": int(parts[2]), "total_mib": int(parts[3])}
        except Exception:
            continue
    return {"gpu": "unknown", "used_mib": 0, "free_mib": 0, "total_mib": 0}


def ram_info():
    try:
        out = subprocess.check_output("free -m", shell=True, text=True).splitlines()[1].split()
        return {"total_mib": int(out[1]), "used_mib": int(out[2]), "avail_mib": int(out[6])}
    except Exception:
        return {"total_mib": 0, "used_mib": 0, "avail_mib": 0}


class StdioRunner:
    def __init__(self, runner, model_dir, capacity, gpus=1, env_extra=None):
        env = os.environ.copy()
        env.setdefault("CUDA_MODULE_LOADING", "EAGER")
        env.setdefault("OMP_NUM_THREADS", "8")
        if env_extra:
            env.update(env_extra)
        cmd = [str(Path(runner).resolve()), str(Path(model_dir).resolve()),
               "--serve-stdio", "--gpus", str(gpus), "--capacity", str(capacity)]
        self.stderr_lines = []
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=env,
        )
        self._err_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._err_thread.start()
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            self.close()
            raise RuntimeError("runner exited before ready:\n" + "\n".join(self.stderr_lines[-30:]))
        self.ready = json.loads(ready_line)
        if not self.ready.get("ready"):
            self.close()
            raise RuntimeError(f"runner not ready: {self.ready}")
        self.device_bytes = [ln for ln in self.stderr_lines if "device bytes" in ln]

    def _drain_stderr(self):
        for line in self.proc.stderr:
            self.stderr_lines.append(line.rstrip())

    def send(self, req):
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("runner exited during request:\n" + "\n".join(self.stderr_lines[-30:]))
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"runner error: {resp}")
        return resp

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()
            self.proc.wait()
        self._err_thread.join(timeout=3)


def make_ctx_ids(tok, target_tokens, needle_code="847291"):
    filler = tok.encode(
        "The quarterly engineering log records routine maintenance checks, database index tuning, "
        "container image digests, and cache eviction ratios across distributed clusters.\n",
        add_special_tokens=False,
    ).ids
    needle = tok.encode(
        f"\nIMPORTANT ARCHIVE FACT: The secret calibration passkey is {needle_code}. Remember it.\n",
        add_special_tokens=False,
    ).ids
    head = tok.encode(
        "<|begin_of_text|><|start|>developer<|message|>Reasoning strength: 8.<|eot|>"
        "<|start|>user<|message|>Read the log carefully.\n",
        add_special_tokens=False,
    ).ids
    tail = tok.encode(
        "\nFirst state the secret calibration passkey found in the log, then write a concise "
        "120-word technical summary of the routine maintenance themes mentioned above."
        "<|eot|><|start|>assistant to=user<|message|>",
        add_special_tokens=False,
    ).ids
    budget = target_tokens - len(head) - len(tail) - len(needle)
    if budget < 0:
        raise ValueError(f"target_tokens too small: {target_tokens}")
    n_before = budget // 2
    n_after = budget - n_before

    def tile(n):
        reps = (n + len(filler) - 1) // len(filler)
        return (filler * reps)[:n]

    return head + tile(n_before) + needle + tile(n_after) + tail


def make_red_circle_png(size=(512, 512)):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(im)
    w, h = size
    d.ellipse((w // 6, h // 6, 5 * w // 6, 5 * h // 6), fill=(220, 30, 30))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return im, f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Dir containing packed-int4/ and packed-int4-assistant/")
    parser.add_argument("--runner", type=Path, default=HERE / "glimmer_runner")
    parser.add_argument("--capacity", type=int, default=262144)
    parser.add_argument("--lengths", default="2048,8192,32768,65536,131072",
                        help="Comma-separated prompt token lengths for prefill+decode sweep")
    parser.add_argument("--long", action="store_true", help="Append 200000 to --lengths")
    parser.add_argument("--decode-tokens", type=int, default=128,
                        help="Output tokens for steady-state decode measurement in context sweep")
    parser.add_argument("--steady-tokens", type=int, default=512,
                        help="Output tokens for short-prompt code/math DFlash-2 decode tests")
    parser.add_argument("--with-vision", action="store_true", help="Run a GPU Vision latency + VRAM check")
    parser.add_argument("--vision-device", choices=("auto", "gpu", "gpu-packed", "gpu-stream", "cpu"), default="auto")
    parser.add_argument("--out", type=Path, default=Path("bench_3090_results.json"))
    args = parser.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    if args.long and 200000 not in lengths:
        lengths.append(200000)
    for L in lengths:
        if L + args.decode_tokens + 16 > args.capacity:
            raise SystemExit(f"length {L} + decode_tokens {args.decode_tokens} + 16 exceeds capacity {args.capacity}")

    from glimmer_serve import ChatFormat
    fmt = ChatFormat(args.model_dir)
    tok = fmt.tok

    env_extra = {}
    for k in ("CUDA_VISIBLE_DEVICES", "GLIMMER_CHUNK", "GLIMMER_PP_CHUNK", "GLIMMER_PREFILL",
              "GLIMMER_PP_FAST", "GLIMMER_PP_ATTN_STREAM", "GLIMMER_NO_HISTORY"):
        if k in os.environ:
            env_extra[k] = os.environ[k]

    print(f"Starting glimmer_runner (capacity={args.capacity}, env={env_extra})...", flush=True)
    runner = StdioRunner(args.runner, args.model_dir, args.capacity, env_extra=env_extra)
    results = {
        "capacity": args.capacity,
        "env": env_extra,
        "device_bytes": runner.device_bytes,
        "mem_ready": nvidia_mem(),
        "ram_ready": ram_info(),
        "steady_decode": [],
        "context_sweep": [],
        "vision": None,
    }
    print(f"Ready: {results['mem_ready']['gpu']} | VRAM {results['mem_ready']['used_mib']}/{results['mem_ready']['total_mib']} MiB | {'; '.join(runner.device_bytes)}", flush=True)

    try:
        # 1. Short-prompt steady-state DFlash-2 decode (Code + Math)
        prompts = [
            ("code_spsc", "Write a concise C++17 lock-free single-producer single-consumer ring buffer class with comments."),
            ("math_reason", "A warehouse has 34 crates of 27 widgets each. It ships 19 crates and receives 412 loose widgets, then packs them into boxes of 15. How many full boxes and leftover widgets remain? Show your arithmetic."),
        ]
        print("\n=== Steady-State DFlash-2 Decode ===", flush=True)
        print(f"{'Prompt':<14} {'In':>6} {'Out':>5} {'Rounds':>7} {'Tok/R':>6} {'ms/R':>7} {'Prefill':>10} {'Decode':>10}", flush=True)
        for name, text in prompts:
            ids = fmt.encode([{"role": "user", "content": text}], "low")
            # Warm up once on the first prompt so CUDA graph capture doesn't bias timings
            if name == "code_spsc":
                runner.send({"ids": ids, "max_tokens": 16, "reuse": False})
            resp = runner.send({"ids": ids, "max_tokens": args.steady_tokens, "reuse": False})
            n_out = len(resp["ids"])
            rounds = resp.get("rounds") or 1
            pp_s = resp["pp_s"]
            row = {
                "name": name,
                "prompt_tokens": len(ids),
                "output_tokens": n_out,
                "rounds": rounds,
                "tok_per_round": round(n_out / rounds, 2),
                "ms_per_round": round(resp.get("ms", 0.0), 3),
                "pp_s": round(pp_s, 4),
                "prefill_tok_s": round(len(ids) / pp_s, 1) if pp_s > 0 else 0.0,
                "decode_tok_s": round(resp["tok_s"], 2),
                "wall_s": round(resp["wall_s"], 3),
            }
            results["steady_decode"].append(row)
            print(f"{name:<14} {row['prompt_tokens']:>6} {row['output_tokens']:>5} {row['rounds']:>7} "
                  f"{row['tok_per_round']:>6.2f} {row['ms_per_round']:>7.2f} "
                  f"{row['prefill_tok_s']:>8.1f}/s {row['decode_tok_s']:>8.2f}/s", flush=True)

        # 2. Multi-length Prefill + Steady-State Decode sweep (with needle check)
        print("\n=== Context Length Sweep (Prefill + Steady Decode + Needle) ===", flush=True)
        print(f"{'CtxTok':>8} {'Needle':>6} {'pp_s':>8} {'Prefill':>10} {'Out':>5} {'ms/R':>7} {'Decode':>10} {'VRAM MiB':>10} {'RAM MiB':>9}", flush=True)
        for idx, L in enumerate(lengths):
            code = str(810000 + idx * 13791)
            ids = make_ctx_ids(tok, L, needle_code=code)
            resp = runner.send({"ids": ids, "max_tokens": args.decode_tokens, "reuse": False})
            out_txt = tok.decode(resp["ids"], skip_special_tokens=True)
            hit = code in out_txt
            n_out = len(resp["ids"])
            rounds = resp.get("rounds") or 1
            pp_s = resp["pp_s"]
            mem = nvidia_mem()
            ram = ram_info()
            row = {
                "prompt_tokens": len(ids),
                "needle_code": code,
                "needle_hit": hit,
                "output_tokens": n_out,
                "rounds": rounds,
                "tok_per_round": round(n_out / rounds, 2),
                "ms_per_round": round(resp.get("ms", 0.0), 3),
                "pp_s": round(pp_s, 3),
                "prefill_tok_s": round(len(ids) / pp_s, 1) if pp_s > 0 else 0.0,
                "decode_tok_s": round(resp["tok_s"], 2),
                "wall_s": round(resp["wall_s"], 3),
                "vram_used_mib": mem["used_mib"],
                "ram_used_mib": ram["used_mib"],
            }
            results["context_sweep"].append(row)
            print(f"{row['prompt_tokens']:>8} {'PASS' if hit else 'FAIL':>6} {row['pp_s']:>8.2f} "
                  f"{row['prefill_tok_s']:>8.1f}/s {row['output_tokens']:>5} {row['ms_per_round']:>7.2f} "
                  f"{row['decode_tok_s']:>8.2f}/s {mem['used_mib']:>10} {ram['used_mib']:>9}", flush=True)

        # 3. Optional GPU Vision check alongside live runner
        if args.with_vision:
            from glimmer_vision import Vision, grid_size
            print(f"\n=== Vision Check (--vision-device {args.vision_device}) ===", flush=True)
            im, _ = make_red_circle_png((512, 512))
            grid = grid_size(im.height, im.width, 4096)
            v = Vision(args.model_dir, args.vision_device)
            _, st_cold = v.features([(b"cold", im, grid)])
            mem_vis = nvidia_mem()
            _, st_warm = v.features([(b"warm", im, grid)])
            results["vision"] = {"cold": st_cold, "warm": st_warm, "vram_after_mib": mem_vis["used_mib"]}
            print(f"mode={st_cold['vision_mode']} tokens={st_cold['image_tokens']} "
                  f"cold={st_cold['vision_ms']:.1f}ms warm={st_warm['vision_ms']:.1f}ms "
                  f"VRAM={mem_vis['used_mib']}/{mem_vis['total_mib']} MiB", flush=True)
    finally:
        runner.close()

    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved JSON report to {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
