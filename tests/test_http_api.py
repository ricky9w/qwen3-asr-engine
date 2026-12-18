#!/usr/bin/env python3
"""End-to-end HTTP API, idle-unload, and transparent-reload integration test."""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def http_json(url: str, headers=None, method="GET", data=None, timeout=30):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = body
        return exc.code, parsed


def post_multipart(url: str, api_key: str, fields: dict, file_path: str, timeout=120):
    boundary = "----QasrTestBoundary7MA4YWxkTrZu0gW"
    parts = []
    for k, v in fields.items():
        if isinstance(v, list):
            for item in v:
                parts.append(
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                    f"{item}\r\n".encode("utf-8")
                )
        else:
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n".encode("utf-8")
            )
    fp = Path(file_path)
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{fp.name}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
    )
    parts.append(fp.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    return http_json(url, headers=headers, method="POST", data=body, timeout=timeout)


def gpu_mem_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0])


def validate_verbose_json(res: dict, name: str):
    for key in ("task", "language", "duration", "text", "segments", "finish_reason", "chunks", "words"):
        assert key in res, f"{name}: missing key {key}"
    assert res["task"] == "transcribe"
    assert isinstance(res["duration"], (int, float)) and res["duration"] > 0
    assert isinstance(res["segments"], list)
    assert isinstance(res["words"], list)
    assert isinstance(res["chunks"], list) and len(res["chunks"]) > 0
    for seg in res["segments"]:
        assert all(k in seg for k in ("id", "start", "end", "text"))
    for w in res["words"]:
        assert all(k in w for k in ("word", "start", "end"))
        assert w["end"] >= w["start"]


def post_raw(url: str, api_key: str, fields: dict, file_path: str, timeout=120):
    boundary = "----QasrTestBoundary7MA4YWxkTrZu0gW"
    parts = []
    for k, v in fields.items():
        if isinstance(v, list):
            for item in v:
                parts.append(
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                    f"{item}\r\n".encode("utf-8")
                )
        else:
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n".encode("utf-8")
            )
    fp = Path(file_path)
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{fp.name}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
    )
    parts.append(fp.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


def submit_and_wait(base_url: str, key: str, audio: str, context: str, name: str, check_health_during=False):
    t0 = time.monotonic()
    st, job = post_multipart(
        f"{base_url}/v1/jobs",
        key,
        {
            "response_format": "verbose_json",
            "timestamp_granularities[]": ["word"],
            "context": context,
        },
        audio,
    )
    assert st == 202, f"{name}: expected 202, got {st}: {job}"
    assert "id" in job and "status" in job and "progress" in job
    jid = job["id"]
    headers = {"Authorization": f"Bearer {key}"}
    health_checked = False
    while True:
        if check_health_during and not health_checked:
            th0 = time.monotonic()
            hst, hbody = http_json(f"{base_url}/health", timeout=2.0)
            h_ms = (time.monotonic() - th0) * 1000.0
            assert hst == 200 and h_ms < 1000.0, f"{name}: /health blocked ({h_ms:.1f}ms, st={hst})"
            print(f"[PASS] /health non-blocking during {name}: {h_ms:.1f} ms | {hbody}")
            health_checked = True
        st, cur = http_json(f"{base_url}/v1/jobs/{jid}", headers=headers)
        assert st == 200, f"{name}: poll got {st}: {cur}"
        if cur["status"] in ("done", "failed"):
            elapsed = time.monotonic() - t0
            assert cur["status"] == "done", f"{name}: job failed: {cur}"
            res = cur["result"]
            assert isinstance(res, dict), f"{name}: result is not dict: {type(res)}"
            validate_verbose_json(res, name)
            return elapsed, res
        time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--key", required=True)
    ap.add_argument("--items", nargs="+", required=True, help="name=audio_path::context")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--idle-wait-s", type=int, default=26)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {args.key}"}

    # 1. Health check (unloaded)
    st, h = http_json(f"{args.url}/health")
    assert st == 200, f"/health returned {st}"
    assert h["status"] == "ok" and h["recognition"] == "unloaded" and h["aligner"] == "unloaded", h
    mem0 = gpu_mem_mib()
    print(f"[PASS] /health unloaded: {h} | gpu_mem={mem0} MiB")

    # 2. Auth + ready-check
    st, _ = http_json(f"{args.url}/v1/jobs/ready-check")
    assert st == 401, f"expected 401 without key, got {st}"
    st, _ = http_json(f"{args.url}/v1/jobs/ready-check", headers={"Authorization": "Bearer wrong"})
    assert st == 401, f"expected 401 with bad key, got {st}"
    st, _ = http_json(f"{args.url}/v1/jobs/ready-check", headers=headers)
    assert st == 404, f"expected 404 ready-check, got {st}"
    print("[PASS] auth 401 + ready-check 404")

    # 3. Full async jobs
    parsed = []
    for spec in args.items:
        name, rest = spec.split("=", 1)
        audio, ctx = rest.split("::", 1)
        parsed.append((name, audio, ctx))

    for i, (name, audio, ctx) in enumerate(parsed):
        elapsed, res = submit_and_wait(args.url, args.key, audio, ctx, name, check_health_during=(i == 0 or i == len(parsed) - 1))
        (out_dir / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[PASS] job {name}: dur={res['duration']:.1f}s wall={elapsed:.2f}s "
            f"({res['duration']/elapsed:.1f}x RT) segs={len(res['segments'])} words={len(res['words'])} "
            f"finish={res['finish_reason']} lang={res['language']}"
        )
        if i == 0:
            st, h = http_json(f"{args.url}/health")
            assert h["recognition"] == "loaded" and h["aligner"] == "loaded", h
            print(f"[PASS] /health loaded after first job: {h} | gpu_mem={gpu_mem_mib()} MiB")

    # 3b. Sync endpoint /v1/audio/transcriptions (srt + text)
    sync_name, sync_audio, sync_ctx = parsed[0]
    st, ctype, srt_body = post_raw(
        f"{args.url}/v1/audio/transcriptions",
        args.key,
        {"response_format": "srt", "context": sync_ctx},
        sync_audio,
    )
    assert st == 200 and "subrip" in ctype and "-->" in srt_body, f"sync srt failed: {st} {ctype} {srt_body[:120]}"
    st, ctype, txt_body = post_raw(
        f"{args.url}/v1/audio/transcriptions",
        args.key,
        {"response_format": "text", "context": sync_ctx},
        sync_audio,
    )
    assert st == 200 and "text/plain" in ctype and len(txt_body.strip()) > 0, f"sync text failed: {st} {ctype}"
    print(f"[PASS] sync /v1/audio/transcriptions srt ({len(srt_body)}B) + text ({len(txt_body)}B)")

    # 4. Idle auto-unload test
    print(f"Waiting {args.idle_wait_s}s for idle unload...")
    time.sleep(args.idle_wait_s)
    st, h = http_json(f"{args.url}/health")
    mem_idle = gpu_mem_mib()
    assert h["recognition"] == "unloaded" and h["aligner"] == "unloaded", f"expected unloaded, got {h}"
    assert mem_idle <= mem0 + 250, f"expected VRAM near {mem0} MiB after unload, got {mem_idle} MiB"
    print(f"[PASS] idle unload: {h} | gpu_mem={mem_idle} MiB (baseline {mem0} MiB)")

    # 5. Transparent reload on next request
    name, audio, ctx = parsed[-1]
    elapsed, res = submit_and_wait(args.url, args.key, audio, ctx, f"{name}_reload")
    print(f"[PASS] transparent reload ({name}): dur={res['duration']:.1f}s wall={elapsed:.2f}s (includes reload)")
    print("ALL HTTP API TESTS PASSED")


if __name__ == "__main__":
    main()
