#!/usr/bin/env python3
"""Kaggle T4x2 deploy: Qwen4-35B-A3B-Uncensored AD-IQ4_XS v6 + Repair LoRA
llama.cpp server + Cloudflare quick tunnel. Prints TUNNEL_URL and API_KEY lines.
"""
import os, subprocess, sys, time, secrets, re, threading, json, urllib.request

def log(*a):
    print("[deploy]", *a, flush=True)

def run(cmd, **kw):
    log("$", " ".join(cmd) if isinstance(cmd, list) else cmd)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)

log("disk/gpu:"); run("df -h /tmp /kaggle/working; nvidia-smi -L; free -g | head -2; nproc")

MODEL_DIR = "/tmp/model"; os.makedirs(MODEL_DIR, exist_ok=True)
BASE = "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/v6/"
FILES = {
 "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf": 22.63e9,
 "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf": 12.80e9,
 "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf": 0,
}
for f, approx in FILES.items():
    dest = os.path.join(MODEL_DIR, f)
    if os.path.exists(dest) and os.path.getsize(dest) > approx * 0.95 and os.path.getsize(dest) > 1000:
        log("exists", f, os.path.getsize(dest)); continue
    run(["wget", "-nv", "-c", "--tries=10", "--timeout=30", "-O", dest + ".part", BASE + f])
    os.rename(dest + ".part", dest)
    log("downloaded", f, os.path.getsize(dest))

if not os.path.exists("/tmp/llama-server"):
    # Fast path: official prebuilt CUDA binary (skips ~35min compile).
    # Falls back to source build below if download or device check fails.
    try:
        REL = "https://github.com/ggml-org/llama.cpp/releases/download/b13833/"
        run("mkdir -p /tmp/llama-prebuilt && cd /tmp/llama-prebuilt && "
            "wget -nv -c --tries=5 --timeout=30 " + REL + "llama-b13833-bin-ubuntu-cuda-12.8-x64.tar.gz && "
            "wget -nv -c --tries=5 --timeout=30 " + REL + "cudart-llama-b13833-bin-ubuntu-cuda-12.8-x64.tar.gz && "
            "tar xzf llama-b13833-bin-ubuntu-cuda-12.8-x64.tar.gz && "
            "tar xzf cudart-llama-b13833-bin-ubuntu-cuda-12.8-x64.tar.gz && "
            "find /tmp/llama-prebuilt -name llama-server -type f")
        found = subprocess.check_output(
            "find /tmp/llama-prebuilt -name llama-server -type f | head -1",
            shell=True, text=True).strip()
        if not found:
            raise RuntimeError("prebuilt llama-server not found after extract")
        libdir = os.path.dirname(found)
        env = dict(os.environ, LD_LIBRARY_PATH=libdir + ":/tmp/llama-prebuilt:" +
                   os.environ.get("LD_LIBRARY_PATH", ""))
        out = subprocess.run([found, "--list-devices"], capture_output=True,
                             text=True, timeout=120, env=env)
        log("prebuilt --list-devices rc", out.returncode,
            (out.stdout + out.stderr)[-800:])
        if out.returncode != 0 or "CUDA" not in (out.stdout + out.stderr):
            raise RuntimeError("prebuilt binary cannot see CUDA device")
        os.environ["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]
        run(f"cp {found} /tmp/llama-server && chmod +x /tmp/llama-server")
        log("PREBUILT_OK", found)
    except Exception as e:
        log("PREBUILT_FAILED, falling back to source build:", e)
        os.environ.pop("LD_LIBRARY_PATH", None)
if not os.path.exists("/tmp/llama-server"):
    if not os.path.exists("/tmp/llama.cpp"):
        run("git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp")
    os.environ["LIBRARY_PATH"] = "/usr/local/cuda/lib64/stubs:" + os.environ.get("LIBRARY_PATH","")
    run("cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build -DBUILD_SHARED_LIBS=OFF "
        "-DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release "
        "-DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs "
        "-DCMAKE_EXE_LINKER_FLAGS='-Wl,--allow-shlib-undefined'")
    run(f"cmake --build /tmp/llama.cpp/build --config Release -j{os.cpu_count()} --target llama-server")
    run("cp /tmp/llama.cpp/build/bin/llama-server /tmp/llama-server && rm -rf /tmp/llama.cpp")
    os.environ.pop("LIBRARY_PATH", None)
run("/tmp/llama-server --version || true")

if not os.path.exists("/tmp/cloudflared"):
    run("wget -nv -c --tries=10 --timeout=30 -O /tmp/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /tmp/cloudflared")

API_KEY = os.environ.get("QWEN_API_KEY") or ("qwen4-" + secrets.token_hex(16))
print("API_KEY=" + API_KEY, flush=True)

server_cmd = [
 "/tmp/llama-server",
 "-m", os.path.join(MODEL_DIR, "Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf"),
 "--lora", os.path.join(MODEL_DIR, "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"),
 "-ngl", "99", "--split-mode", "layer", "--tensor-split", "50,50",
 "--load-mode", "mmap", "--lazy-mode", "on",
 "-ot", "per_layer_token_embd=CPU",
 "-c", "32768", "-np", "1", "-b", "2048", "-ub", "512",
 "-fa", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
 "--jinja", "--host", "127.0.0.1", "--port", "8080",
 "--api-key", API_KEY,
]
os.environ.pop("LIBRARY_PATH", None)
log("starting server")
srv = subprocess.Popen(server_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

def pump(p, tag):
    for line in p.stdout:
        print(tag, line.rstrip(), flush=True)
threading.Thread(target=pump, args=(srv, "[server]"), daemon=True).start()

deadline = time.time() + 1800
ready = False
while time.time() < deadline:
    if srv.poll() is not None:
        log("SERVER_EXITED code", srv.returncode); sys.exit(1)
    try:
        req = urllib.request.Request("http://127.0.0.1:8080/health",
                                     headers={"Authorization": "Bearer " + API_KEY})
        with urllib.request.urlopen(req, timeout=5) as r:
            body = r.read().decode()
            log("health", r.status, body[:200])
            if r.status == 200:
                ready = True; break
    except Exception:
        pass
    time.sleep(10)
if not ready:
    log("SERVER_NOT_READY"); sys.exit(1)
log("SERVER_READY")
run("nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv")

payload = json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
                      "max_tokens": 200, "temperature": 0.7}).encode()
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=payload,
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + API_KEY})
t0 = time.time()
with urllib.request.urlopen(req, timeout=600) as r:
    resp = json.load(r)
log("SMOKE_SECONDS", round(time.time() - t0, 1))
log("SMOKE_REPLY", resp["choices"][0]["message"]["content"][:500])
log("SMOKE_USAGE", resp.get("usage"))

run("ls -la /tmp/cloudflared; /tmp/cloudflared --version || true")
url = None
tun = None
for attempt in range(3):
    log("tunnel attempt", attempt + 1)
    tun_log = open("/tmp/cloudflared.log", "w")
    tun = subprocess.Popen(["/tmp/cloudflared", "tunnel", "--url", "http://127.0.0.1:8080",
                            "--no-autoupdate", "--protocol", "http2"],
                           stdout=tun_log, stderr=subprocess.STDOUT)
    for _ in range(90):
        time.sleep(1)
        if tun.poll() is not None:
            break
        try:
            text = open("/tmp/cloudflared.log").read()
        except Exception:
            text = ""
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", text)
        if m:
            url = m.group(0)
            break
    if url:
        break
    log("tunnel attempt failed, log tail:", open("/tmp/cloudflared.log").read()[-1500:])
    try:
        tun.kill()
    except Exception:
        pass
    time.sleep(5)
if not url:
    log("cloudflare failed, trying localhost.run ssh tunnel")
    tun_log = open("/tmp/localhostrun.log", "w")
    tun = subprocess.Popen(["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=30",
                            "-R", "80:127.0.0.1:8080", "nokey@localhost.run"],
                           stdout=tun_log, stderr=subprocess.STDOUT)
    for _ in range(90):
        time.sleep(1)
        if tun.poll() is not None:
            break
        try:
            text = open("/tmp/localhostrun.log").read()
        except Exception:
            text = ""
        m = re.search(r"https://[a-z0-9-]+\.lhr\.life", text)
        if m:
            url = m.group(0)
            break
    if not url:
        log("TUNNEL_NO_URL localhostrun tail:", open("/tmp/localhostrun.log").read()[-1500:])
if url:
    print("TUNNEL_URL=" + url, flush=True)
    print("OPENAI_BASE=" + url + "/v1", flush=True)

log("KEEPALIVE_START tunnel=", url)
while True:
    if srv.poll() is not None:
        log("SERVER_EXITED code", srv.returncode); sys.exit(1)
    if tun.poll() is not None:
        log("TUNNEL_EXITED code", tun.returncode); sys.exit(1)
    time.sleep(30)
    log("alive", time.strftime("%H:%M:%S"))
