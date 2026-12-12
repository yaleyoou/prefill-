#!/usr/bin/env python3
"""
Automated 2-Node 1P1D SGLang Open-SWE v2.0 Experiment Runner.
Prefill + PD Router run on NODE_P_IP (default 10.120.72.23, TP=2 on NPU 0-1).
Decode + D-Local Host DRAM KV Pool run on NODE_D_IP (default 10.120.72.32, TP=2 on NPU 0-1).

Credentials are read strictly from environment variables (BHS_USER, BHS_PASS, BHS_HOST).
"""
import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BHS_EXEC = REPO_ROOT / "scripts" / "bhs_exec.py"
IMAGE = "quay.io/ascend/sglang:v0.5.20-cann9.0.0-a3"

NODE_P_IP = os.environ.get("NODE_P_IP", "10.0.0.1")
NODE_D_IP = os.environ.get("NODE_D_IP", "10.0.0.2")
NODE_P_SUFFIX = NODE_P_IP.split(".")[-1]
NODE_D_SUFFIX = NODE_D_IP.split(".")[-1]
REMOTE_D_DIR = os.environ.get("REMOTE_D_DIR", "/tmp/decode_prefix_exp")
REMOTE_P_DIR = os.environ.get("REMOTE_P_DIR", "/dev/shm/decode_prefix_exp")


def remote(host_suffix: str, cmd: str, timeout: int = 120) -> str:
    proc = subprocess.run(
        [sys.executable, str(BHS_EXEC), str(host_suffix), cmd, str(timeout)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(
            f"[ERROR host .{host_suffix} rc={proc.returncode}]\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            file=sys.stderr,
        )
        raise RuntimeError(f"Remote command failed on .{host_suffix}")
    return proc.stdout


def sudo_wrap(inner_cmd: str) -> str:
    pw = os.environ["BHS_PASS"]
    b64 = base64.b64encode(inner_cmd.encode("utf-8")).decode("ascii")
    return f"printf '%s\\n' '{pw}' | sudo -S bash -c 'echo {b64} | base64 -d | bash'"


def ensure_model_and_sync():
    print("=== Syncing repo code, Open-SWE v2.0 benchmark, and model weights ===", flush=True)
    # 1. Sync files to Node D (/tgm_rent_data)
    files_to_sync = [
        ("src/superpod_dram_store.py", "superpod_dram_store.py"),
        ("src/decode_kvcache_offload_overlay.py", "decode_kvcache_offload_overlay.py"),
        ("benchmarks/open_swe_replay.py", "open_swe_replay.py"),
        ("datasets/open_swe_v2_benchmark.json", "open_swe_v2_benchmark.json"),
    ]
    remote(
        NODE_D_SUFFIX,
        sudo_wrap(f"mkdir -p {REMOTE_D_DIR}/logs {REMOTE_D_DIR}/results {REMOTE_D_DIR}/acl_cache && chmod -R a+rwX {REMOTE_D_DIR}"),
        30,
    )
    remote(
        NODE_P_SUFFIX,
        sudo_wrap(f"mkdir -p {REMOTE_P_DIR}/logs {REMOTE_P_DIR}/results {REMOTE_P_DIR}/acl_cache {REMOTE_P_DIR}/models/Qwen2.5-7B-Instruct"),
        30,
    )

    for rel_src, dst_name in files_to_sync:
        raw = (REPO_ROOT / rel_src).read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        # Write via chunked python script if large (open_swe_v2_benchmark.json is ~240KB -> stream via HTTP from D to P!)
        if len(b64) <= 32000:
            remote(NODE_D_SUFFIX, sudo_wrap(f"echo {b64} | base64 -d > {REMOTE_D_DIR}/{dst_name}"), 30)
            remote(NODE_P_SUFFIX, sudo_wrap(f"echo {b64} | base64 -d > {REMOTE_P_DIR}/{dst_name}"), 30)
        else:
            # Chunk into 24KB base64 blocks cleanly to stay well below PTY line limits
            remote(NODE_D_SUFFIX, sudo_wrap(f": > {REMOTE_D_DIR}/{dst_name}.b64"), 20)
            for off in range(0, len(b64), 24000):
                chunk = b64[off : off + 24000]
                remote(NODE_D_SUFFIX, sudo_wrap(f"printf '%s' '{chunk}' >> {REMOTE_D_DIR}/{dst_name}.b64"), 20)
            remote(
                NODE_D_SUFFIX,
                sudo_wrap(f"base64 -d {REMOTE_D_DIR}/{dst_name}.b64 > {REMOTE_D_DIR}/{dst_name} && rm -f {REMOTE_D_DIR}/{dst_name}.b64"),
                20,
            )

    # 2. Check if Node P already has Qwen2.5-7B-Instruct + open_swe_v2_benchmark.json in /dev/shm; if not, pull from D via internal bond4 HTTP
    check_p = remote(
        NODE_P_SUFFIX,
        f"test -f {REMOTE_P_DIR}/models/Qwen2.5-7B-Instruct/model-00004-of-00004.safetensors && echo HAVE_MODEL || echo NEED_MODEL",
        20,
    )
    need_model = "NEED_MODEL" in check_p

    remote(
        NODE_D_SUFFIX,
        sudo_wrap(
            f"pkill -f 'http.server 28899' || true; "
            f"nohup python3 -m http.server 28899 --bind {NODE_D_IP} --directory {REMOTE_D_DIR} >/tmp/exp_http.log 2>&1 & sleep 1"
        ),
        25,
    )
    try:
        pull_cmd = "".join(
            f"curl -fsS http://{NODE_D_IP}:28899/{dst_name} -o {REMOTE_P_DIR}/{dst_name}\n"
            for _, dst_name in files_to_sync
        )
        if need_model:
            pull_cmd += (
                f"cd {REMOTE_P_DIR}/models/Qwen2.5-7B-Instruct\n"
                "for mf in config.json configuration.json generation_config.json model.safetensors.index.json "
                "tokenizer_config.json tokenizer.json vocab.json merges.txt "
                "model-00001-of-00004.safetensors model-00002-of-00004.safetensors "
                "model-00003-of-00004.safetensors model-00004-of-00004.safetensors; do\n"
                f"  curl -fsS http://{NODE_D_IP}:28899/models/Qwen2.5-7B-Instruct/$mf -o $mf &\n"
                "done\nwait\n"
            )
        pull_cmd += f"chmod -R a+rwX {REMOTE_P_DIR}"
        remote(NODE_P_SUFFIX, sudo_wrap(pull_cmd), 120)
    finally:
        remote(NODE_D_SUFFIX, sudo_wrap("pkill -f 'http.server 28899' || true"), 20)
    print("Sync complete.", flush=True)


def cleanup_containers(clean_shm: bool = False):
    cmd_p = "docker rm -f exp-pd-router23 exp-pd-p23 exp-pd-client23 >/dev/null 2>&1 || true"
    if clean_shm:
        cmd_p += f"; rm -rf {REMOTE_P_DIR}"
    remote(NODE_P_SUFFIX, sudo_wrap(cmd_p), 30)
    remote(NODE_D_SUFFIX, sudo_wrap("docker rm -f exp-pd-d32 exp-dram-pool32 >/dev/null 2>&1 || true"), 30)


def run_eval(args):
    cleanup_containers(clean_shm=False)

    is_bm = (args.transport == "memfabric_bm")
    bm_world_size = 4 if args.decode_offload else 2
    bm_store_ip = NODE_D_IP if args.decode_offload else NODE_P_IP
    bm_store_url = f"tcp://{bm_store_ip}:24727"

    base_extra_cfg = {
        "backend_name": "superpod_dram",
        "module_path": "superpod_dram_store",
        "class_name": "SuperPodDramStore",
        "server_host": NODE_D_IP,
        "server_port": 25880,
        "prefetch_threshold": args.prefetch_threshold,
        "enable_prepublish": args.enable_prepublish,
        "enable_async_prepublish": not args.disable_async_prepublish,
        "enable_subpage_tail": args.enable_subpage_tail,
        "enable_batch_get": args.enable_batch_get,
        "enable_nonblocking_reap": not args.disable_nonblocking_reap,
        "enable_fastpath_skip": not args.disable_fastpath_skip,
        "decode_stats_path": f"/exp/logs/decode_offload_stats_{args.label}.json",
        "transport": args.transport,
        "interface_v1": 1 if is_bm else 0,
        "bm_store_url": bm_store_url,
        "bm_world_size": bm_world_size,
        "bm_local_dram_gib": args.bm_local_dram_gib,
        "bm_read_mode": args.bm_read_mode,
        "bm_write_mode": args.bm_write_mode,
        "bm_init_delay_s": 4.0,
    }
    extra_cfg_p = dict(base_extra_cfg, bm_rank_base=(2 if args.decode_offload else 0))
    extra_cfg_d = dict(base_extra_cfg, bm_rank_base=0)
    extra_cfg_p_json = json.dumps(extra_cfg_p, separators=(",", ":"))
    extra_cfg_d_json = json.dumps(extra_cfg_d, separators=(",", ":"))

    print(
        f"=== [1/5] Starting Metadata/DRAM Pool on {NODE_D_IP}:25880 "
        f"(transport={args.transport}, lag={args.async_lag_ms}ms, max_pages={args.dram_max_pages}, policy={args.dram_eviction_policy}) ===",
        flush=True,
    )
    remote(
        NODE_D_SUFFIX,
        sudo_wrap(
            f"""rm -f {REMOTE_D_DIR}/logs/decode_offload_stats_{args.label}.json
docker run -d --name exp-dram-pool32 --init --net=host \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  -v {REMOTE_D_DIR}:/exp \
  --entrypoint python3 {IMAGE} \
  /exp/superpod_dram_store.py --serve --host 0.0.0.0 --port 25880 \
  --async-lag-ms {args.async_lag_ms} --max-pages {args.dram_max_pages} \
  --eviction-policy {args.dram_eviction_policy}
for i in $(seq 1 15); do
  if ss -H -ltn "sport = :25880" | grep -q .; then echo DRAM_POOL_READY; exit 0; fi
  sleep 1
done
docker logs exp-dram-pool32; exit 1"""
        ),
        40,
    )

    overlay_23 = (
        f"-v {REMOTE_P_DIR}/decode_kvcache_offload_overlay.py:/sgl-workspace/sglang/python/sglang/srt/disaggregation/decode_kvcache_offload_manager.py:ro"
        if args.use_overlay
        else ""
    )
    overlay_32 = (
        f"-v {REMOTE_D_DIR}/decode_kvcache_offload_overlay.py:/sgl-workspace/sglang/python/sglang/srt/disaggregation/decode_kvcache_offload_manager.py:ro"
        if args.use_overlay
        else ""
    )

    print(f"=== [2/5] Starting Prefill (TP=2, page_size={args.page_size}, thresh={args.prefetch_threshold}) on {NODE_P_IP}:18000 ===", flush=True)
    p_hicache_mem_arg = (
        f"--hicache-size {args.hicache_size_p}"
        if args.hicache_size_p > 0
        else f"--hicache-ratio {args.hicache_ratio_p}"
    )
    p_max_total_tokens_arg = (
        f"--max-total-tokens {args.max_total_tokens_p}"
        if args.max_total_tokens_p > 0
        else ""
    )
    prefill_inner = (
        "unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING; "
        "set +u; source /usr/local/Ascend/ascend-toolkit/set_env.sh; source /usr/local/Ascend/nnal/atb/set_env.sh; set -u; "
        "export PYTHONPATH=/exp:${PYTHONPATH:-} PYTORCH_NPU_ALLOC_CONF=expandable_segments:True SGLANG_SET_CPU_AFFINITY=1 STREAMS_PER_DEVICE=32 "
        "TASK_QUEUE_ENABLE=1 ACL_OP_COMPILER_CACHE_MODE=enable ACL_OP_COMPILER_CACHE_DIR=/exp/acl_cache "
        f"ASCEND_MF_STORE_URL=tcp://{NODE_P_IP}:24717 SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600 TRANSFORMERS_VERBOSITY=error "
        f"HCCL_SOCKET_IFNAME=bond4 GLOO_SOCKET_IFNAME=bond4 HCCL_IF_IP={NODE_P_IP} SGLANG_HOST_IP={NODE_P_IP} HCCL_IF_BASE_PORT=61200; "
        f"exec python3 -m sglang.launch_server "
        f"--model-path /exp/models/Qwen2.5-7B-Instruct --served-model-name qwen25-7b "
        f"--disaggregation-mode prefill --disaggregation-transfer-backend ascend --disaggregation-bootstrap-port 18998 "
        f"--host {NODE_P_IP} --port 18000 --tp-size 2 --device npu --attention-backend ascend --dtype bfloat16 "
        f"--page-size {args.page_size} --context-length 16384 --mem-fraction-static {args.mem_fraction_p} {p_max_total_tokens_arg} --max-running-requests 32 "
        f"--disable-cuda-graph --return-output-ids --enable-cache-report --enable-metrics --trust-remote-code "
        f"--enable-hierarchical-cache {p_hicache_mem_arg} --hicache-mem-layout page_first_direct --hicache-io-backend {args.io_backend} "
        f"--hicache-write-policy write_through --hicache-storage-backend dynamic --hicache-storage-prefetch-policy wait_complete "
        f"--hicache-storage-backend-extra-config '{extra_cfg_p_json}' > /exp/logs/prefill_{args.label}.log 2>&1"
    )
    prefill_b64 = base64.b64encode(prefill_inner.encode("utf-8")).decode("ascii")
    remote(
        NODE_P_SUFFIX,
        sudo_wrap(
            f"""SVM_ARG=""; [[ -e /dev/devmm_svm ]] && SVM_ARG="--device=/dev/devmm_svm"
docker run -d --name exp-pd-p23 --init --privileged=true --net=host --shm-size=16g \
  -v /var/queue_schedule:/var/queue_schedule \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v {REMOTE_P_DIR}:/exp {overlay_23} \
  --device=/dev/davinci0 --device=/dev/davinci1 \
  --device=/dev/davinci_manager --device=/dev/hisi_hdc $SVM_ARG \
  --entrypoint bash {IMAGE} -c "echo {prefill_b64} | base64 -d | bash"
for i in $(seq 1 45); do
  if ss -H -ltn "sport = :24717" | grep -q .; then echo STORE_READY; exit 0; fi
  if ! docker ps --format '{{{{.Names}}}}' | grep -qx exp-pd-p23; then tail -n 60 {REMOTE_P_DIR}/logs/prefill_{args.label}.log; exit 1; fi
  sleep 2
done
tail -n 60 {REMOTE_P_DIR}/logs/prefill_{args.label}.log; exit 1"""
        ),
        110,
    )

    print(
        f"=== [3/5] Starting Decode (TP=2, page_size={args.page_size}, offload={args.decode_offload}, graph={args.enable_npu_graph_decode}) on {NODE_D_IP}:18003 ===",
        flush=True,
    )
    decode_offload_args = ""
    if args.decode_offload:
        decode_offload_args = (
            f"--disaggregation-decode-enable-offload-kvcache "
            f"--hicache-mem-layout page_first_direct --hicache-io-backend {args.io_backend} "
            f"--hicache-storage-backend dynamic "
            f"--hicache-storage-backend-extra-config '{extra_cfg_d_json}' "
        )
    graph_args = (
        "--cuda-graph-max-bs-decode 16 --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 9 10 11 12 16"
        if args.enable_npu_graph_decode
        else "--disable-cuda-graph"
    )
    decode_inner = (
        "unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING; "
        "set +u; source /usr/local/Ascend/ascend-toolkit/set_env.sh; source /usr/local/Ascend/nnal/atb/set_env.sh; set -u; "
        "export PYTHONPATH=/exp:${PYTHONPATH:-} PYTORCH_NPU_ALLOC_CONF=expandable_segments:True SGLANG_SET_CPU_AFFINITY=1 STREAMS_PER_DEVICE=32 "
        "TASK_QUEUE_ENABLE=1 ACL_OP_COMPILER_CACHE_MODE=enable ACL_OP_COMPILER_CACHE_DIR=/exp/acl_cache "
        f"ASCEND_MF_STORE_URL=tcp://{NODE_P_IP}:24717 SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600 TRANSFORMERS_VERBOSITY=error "
        f"SGLANG_HICACHE_DECODE_OFFLOAD_STRIDE={args.offload_stride} "
        f"HCCL_SOCKET_IFNAME=bond4 GLOO_SOCKET_IFNAME=bond4 HCCL_IF_IP={NODE_D_IP} SGLANG_HOST_IP={NODE_D_IP} HCCL_IF_BASE_PORT=61400; "
        f"exec python3 -m sglang.launch_server "
        f"--model-path /exp/models/Qwen2.5-7B-Instruct --served-model-name qwen25-7b "
        f"--disaggregation-mode decode --disaggregation-transfer-backend ascend "
        f"--host {NODE_D_IP} --port 18003 --tp-size 2 --device npu --attention-backend ascend --dtype bfloat16 "
        f"--page-size {args.page_size} --context-length 16384 --mem-fraction-static 0.70 --max-running-requests 32 "
        f"{graph_args} --return-output-ids --enable-cache-report --enable-metrics --trust-remote-code "
        f"{decode_offload_args} > /exp/logs/decode_{args.label}.log 2>&1"
    )
    decode_b64 = base64.b64encode(decode_inner.encode("utf-8")).decode("ascii")
    remote(
        NODE_D_SUFFIX,
        sudo_wrap(
            f"""SVM_ARG=""; [[ -e /dev/devmm_svm ]] && SVM_ARG="--device=/dev/devmm_svm"
docker run -d --name exp-pd-d32 --init --privileged=true --net=host --shm-size=16g \
  -v /var/queue_schedule:/var/queue_schedule \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v {REMOTE_D_DIR}:/exp {overlay_32} \
  --device=/dev/davinci0 --device=/dev/davinci1 \
  --device=/dev/davinci_manager --device=/dev/hisi_hdc $SVM_ARG \
  --entrypoint bash {IMAGE} -c "echo {decode_b64} | base64 -d | bash" """
        ),
        40,
    )

    print("=== [4/5] Waiting for Prefill, Decode, and Starting SGLang PD Router ===", flush=True)
    remote(
        NODE_P_SUFFIX,
        sudo_wrap(
            f"""for i in $(seq 1 70); do
  if curl -fsS --max-time 5 http://{NODE_P_IP}:18000/health >/dev/null 2>&1; then echo P_READY; exit 0; fi
  if ! docker ps --format '{{{{.Names}}}}' | grep -qx exp-pd-p23; then tail -n 80 {REMOTE_P_DIR}/logs/prefill_{args.label}.log; exit 1; fi
  sleep 3
done
tail -n 80 {REMOTE_P_DIR}/logs/prefill_{args.label}.log; exit 1"""
        ),
        240,
    )
    remote(
        NODE_D_SUFFIX,
        sudo_wrap(
            f"""for i in $(seq 1 90); do
  if curl -fsS --max-time 5 http://{NODE_D_IP}:18003/health >/dev/null 2>&1; then echo D_READY; exit 0; fi
  if ! docker ps --format '{{{{.Names}}}}' | grep -qx exp-pd-d32; then tail -n 80 {REMOTE_D_DIR}/logs/decode_{args.label}.log; exit 1; fi
  sleep 3
done
tail -n 80 {REMOTE_D_DIR}/logs/decode_{args.label}.log; exit 1"""
        ),
        300,
    )
    remote(
        NODE_P_SUFFIX,
        sudo_wrap(
            f"""docker run -d --name exp-pd-router23 --init --net=host \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v {REMOTE_P_DIR}:/exp \
  --entrypoint python3 {IMAGE} \
  -m sglang_router.launch_router --pd-disaggregation --policy round_robin \
  --prefill http://{NODE_P_IP}:18000 18998 \
  --decode http://{NODE_D_IP}:18003 \
  --host {NODE_P_IP} --port 16688
for i in $(seq 1 25); do
  if curl -fsS --max-time 3 http://{NODE_P_IP}:16688/health >/dev/null 2>&1; then echo ROUTER_READY; exit 0; fi
  sleep 1
done
docker logs exp-pd-router23; exit 1"""
        ),
        45,
    )

    if is_bm:
        print(f"=== [4b/5] Waiting for MemFabric BigMemory Pool ({bm_world_size}/{bm_world_size} ranks joined) ===", flush=True)
        remote(
            NODE_P_SUFFIX,
            sudo_wrap(
                f"""docker run --rm --net=host -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONPATH=/exp -v {REMOTE_P_DIR}:/exp \
  --entrypoint python3 {IMAGE} -c "
import sys, time, superpod_dram_store as s
for _ in range(90):
    st = s.admin_cmd('{NODE_D_IP}', 25880, 'stats')
    r = st.get('bm_ranks_ready', 0)
    if r >= {bm_world_size}:
        print(f'BM_POOL_READY ({{r}}/{bm_world_size})', flush=True)
        sys.exit(0)
    time.sleep(1.0)
print(f'BM_POOL_TIMEOUT (ready={{r}}/{bm_world_size})', flush=True)
sys.exit(1)
" || (tail -n 60 {REMOTE_P_DIR}/logs/prefill_{args.label}.log; exit 1)"""
            ),
            120,
        )

    if args.two_pass_steady:
        print(f"=== [5a/5] Pass-1 Full-Shape Steady-State Warmup ({args.label}) ===", flush=True)
        remote(
            NODE_P_SUFFIX,
            sudo_wrap(
                f"""docker run --rm --name exp-pd-client23 --net=host \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v {REMOTE_P_DIR}:/exp \
  --entrypoint python3 {IMAGE} \
  /exp/open_swe_replay.py \
  --label warmup_{args.label} \
  --router-url http://{NODE_P_IP}:16688 \
  --model-path /exp/models/Qwen2.5-7B-Instruct \
  --dataset-path /exp/open_swe_v2_benchmark.json \
  --num-trajectories {args.num_trajectories} \
  --max-turns {args.max_turns} \
  --concurrency {args.concurrency} \
  --inter-turn-ms {args.inter_turn_ms} \
  --skip-warmup >/dev/null
sleep 1.0
curl -fsS -X POST http://{NODE_P_IP}:18000/flush_cache >/dev/null
docker run --rm --net=host -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v {REMOTE_P_DIR}:/exp \
  --entrypoint python3 {IMAGE} \
  /exp/superpod_dram_store.py --host {NODE_D_IP} --port 25880 --admin clear >/dev/null
sleep 0.5
echo PASS1_WARMUP_AND_FLUSH_OK"""
            ),
            600,
        )
        warmup_flag = "--skip-warmup"
    else:
        warmup_flag = (
            f"--steady-state-warmup --dram-clear-host {NODE_D_IP} --dram-clear-port 25880"
            if args.steady_state_warmup
            else ""
        )
    print(f"=== [5/5] Running Open-SWE v2.0 Multi-Turn Replay ({args.label}) ===", flush=True)
    out = remote(
        NODE_P_SUFFIX,
        sudo_wrap(
            f"""docker run --rm --name exp-pd-client23 --net=host \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v {REMOTE_P_DIR}:/exp \
  --entrypoint python3 {IMAGE} \
  /exp/open_swe_replay.py \
  --label {args.label} \
  --router-url http://{NODE_P_IP}:16688 \
  --model-path /exp/models/Qwen2.5-7B-Instruct \
  --dataset-path /exp/open_swe_v2_benchmark.json \
  --num-trajectories {args.num_trajectories} \
  --max-turns {args.max_turns} \
  --concurrency {args.concurrency} \
  --inter-turn-ms {args.inter_turn_ms} \
  {warmup_flag} \
  --output-json /exp/results/{args.label}.json
echo "=== DRAM_POOL_STATS ==="
docker run --rm --net=host -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v {REMOTE_P_DIR}:/exp \
  --entrypoint python3 {IMAGE} \
  /exp/superpod_dram_store.py --host {NODE_D_IP} --port 25880 --admin stats"""
        ),
        600,
    )

    j_s = out.find("=== OPEN_SWE_JSON_BEGIN ===")
    j_e = out.find("=== OPEN_SWE_JSON_END ===")
    s_s = out.find("=== DRAM_POOL_STATS ===")
    if j_s == -1 or j_e == -1:
        print(out)
        raise RuntimeError("Missing OPEN_SWE_JSON markers")

    result = json.loads(out[j_s + len("=== OPEN_SWE_JSON_BEGIN ===") : j_e].strip())
    if s_s != -1:
        sraw = out[s_s + len("=== DRAM_POOL_STATS ===") :]
        b0, b1 = sraw.find("{"), sraw.rfind("}")
        if b0 != -1 and b1 != -1:
            result["dram_pool_stats"] = json.loads(sraw[b0 : b1 + 1])

    if args.decode_offload and args.use_overlay:
        try:
            dstat_out = remote(
                NODE_D_SUFFIX,
                f"sleep 1.2; cat {REMOTE_D_DIR}/logs/decode_offload_stats_{args.label}.json 2>/dev/null || true",
                20,
            )
            b0, b1 = dstat_out.find("{"), dstat_out.rfind("}")
            if b0 != -1 and b1 != -1:
                result["decode_offload_stats"] = json.loads(dstat_out[b0 : b1 + 1])
        except Exception:
            pass

    out_path = Path(args.output_json) if args.output_json else (REPO_ROOT / "results" / f"{args.label}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--cleanup", action="store_true")
    ap.add_argument("--clean-shm", action="store_true")
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--page-size", type=int, default=128)
    ap.add_argument("--offload-stride", type=int, default=128)
    ap.add_argument("--prefetch-threshold", type=int, default=256)
    ap.add_argument("--decode-offload", action="store_true")
    ap.add_argument("--use-overlay", action="store_true")
    ap.add_argument("--enable-prepublish", action="store_true")
    ap.add_argument("--disable-async-prepublish", action="store_true")
    ap.add_argument("--disable-nonblocking-reap", action="store_true")
    ap.add_argument("--disable-fastpath-skip", action="store_true")
    ap.add_argument("--enable-subpage-tail", action="store_true")
    ap.add_argument("--enable-batch-get", action="store_true")
    ap.add_argument("--enable-npu-graph-decode", action="store_true")
    ap.add_argument("--io-backend", type=str, default="direct", choices=["direct", "kernel_ascend"])
    ap.add_argument("--transport", type=str, default="tcp", choices=["tcp", "memfabric_bm"])
    ap.add_argument("--bm-read-mode", type=str, default="g2l_bounce", choices=["g2l_bounce", "g2h"])
    ap.add_argument("--bm-write-mode", type=str, default="h2d_l2g_bounce", choices=["h2d_l2g_bounce", "h2g"])
    ap.add_argument("--bm-local-dram-gib", type=int, default=2)
    ap.add_argument("--async-lag-ms", type=float, default=120.0)
    ap.add_argument("--dram-max-pages", type=int, default=0)
    ap.add_argument(
        "--dram-eviction-policy",
        type=str,
        default="ancestor_heat",
        choices=["lru", "ancestor_heat"],
    )
    ap.add_argument("--mem-fraction-p", type=float, default=0.70)
    ap.add_argument("--max-total-tokens-p", type=int, default=0)
    ap.add_argument("--hicache-size-p", type=int, default=0)
    ap.add_argument("--hicache-ratio-p", type=float, default=1.5)
    ap.add_argument("--num-trajectories", type=int, default=6)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--inter-turn-ms", type=float, default=0.0)
    ap.add_argument("--steady-state-warmup", action="store_true")
    ap.add_argument("--two-pass-steady", action="store_true")
    ap.add_argument("--output-json", type=str, default="")
    args = ap.parse_args()

    if args.sync:
        ensure_model_and_sync()
    if args.label:
        run_eval(args)
    if args.cleanup:
        cleanup_containers(clean_shm=args.clean_shm)
