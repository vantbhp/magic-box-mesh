#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tier-2 Full Quality Evaluator (IFEval, HumanEval / HumanEval+, GPQA Diamond).

Routes 100% of inference requests through magic-box-mesh (/v1/chat/completions)
using SSE streaming (stream=true) so Mesh TTFT/TBT watchdogs operate in real
streaming mode without false non-streaming TTFT timeouts on long CoT traces.

Grades strictly with official libraries:
  - IFEval (541 prompts): lm_eval.tasks.ifeval.utils.process_results
  - HumanEval / HumanEval+ (164 problems): evalplus.sanitize + evalplus.evaluate
  - GPQA Diamond (198 questions): lm_eval.tasks.gpqa.cot_zeroshot.utils.process_docs
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Optional

import aiohttp


SPECIAL_TRAILING_TOKENS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot|>",
    "<|eom|>",
    "<|end|>",
    "<|return|>",
    "</s>",
)


def strip_reasoning_channel(model: str, raw_text: str) -> tuple[str, bool]:
    """Strip explicit model reasoning channel delimiters while preserving final answer."""
    text = raw_text or ""
    had_delim = False

    if "[/THINK]" in text:
        text = text.rsplit("[/THINK]", 1)[-1]
        had_delim = True
    elif "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
        had_delim = True
    elif "<|start|>assistant to=user<|message|>" in text:
        text = text.rsplit("<|start|>assistant to=user<|message|>", 1)[-1]
        had_delim = True
    elif "assistant to=user<|message|>" in text:
        text = text.rsplit("assistant to=user<|message|>", 1)[-1]
        had_delim = True
    elif "assistant to=user" in text:
        text = text.rsplit("assistant to=user", 1)[-1]
        had_delim = True

    for tok in SPECIAL_TRAILING_TOKENS:
        text = text.replace(tok, "")
    text = text.replace("<|message|>", "").replace("<|start|>", "")
    return text.strip(), had_delim


async def stream_chat_completion(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Call magic-box-mesh /v1/chat/completions with SSE streaming."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    # Preserve explicit reasoning delimiters on SGLang models running without --reasoning-parser.
    if model in ("qwen4-35b", "muse-glimmer-30b"):
        payload["skip_special_tokens"] = False

    retries_503 = 0
    last_err = ""
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: Optional[str] = None
        usage: Optional[dict[str, Any]] = None
        ttft_ms: Optional[float] = None

        try:
            timeout = aiohttp.ClientTimeout(total=300, sock_read=60)
            async with session.post(url, json=payload, timeout=timeout) as resp:
                status = resp.status
                if status in (429, 502, 503, 504):
                    retries_503 += 1
                    last_err = f"HTTP {status}"
                    if attempt < max_retries:
                        await asyncio.sleep(2.0 * (attempt + 1))
                        continue
                    return {
                        "ok": False,
                        "status": status,
                        "error": last_err,
                        "raw_text": "",
                        "final_text": "",
                        "retries_503": retries_503,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }
                if status != 200:
                    err_body = (await resp.text())[:300]
                    return {
                        "ok": False,
                        "status": status,
                        "error": f"HTTP {status}: {err_body}",
                        "raw_text": "",
                        "final_text": "",
                        "retries_503": retries_503,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }

                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        ch = choices[0]
                        if ch.get("finish_reason"):
                            finish_reason = str(ch["finish_reason"])
                        delta = ch.get("delta") or {}
                        c = delta.get("content")
                        rc = delta.get("reasoning_content") or delta.get("reasoning")
                        if c:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            content_parts.append(c)
                        if rc:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            reasoning_parts.append(rc)

                raw_text = "".join(content_parts)
                final_text, had_delim = strip_reasoning_channel(model, raw_text)
                return {
                    "ok": True,
                    "status": 200,
                    "raw_text": raw_text,
                    "reasoning_text": "".join(reasoning_parts),
                    "final_text": final_text,
                    "had_reasoning_delim": had_delim,
                    "finish_reason": finish_reason,
                    "usage": usage,
                    "ttft_ms": ttft_ms,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    "retries_503": retries_503,
                }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            return {
                "ok": False,
                "status": 0,
                "error": last_err,
                "raw_text": "",
                "final_text": "",
                "retries_503": retries_503,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
    return {"ok": False, "status": 0, "error": last_err, "raw_text": "", "final_text": "", "retries_503": retries_503}


async def run_batch_prompts(
    base_url: str,
    model: str,
    items: list[tuple[Any, list[dict[str, str]]]],
    concurrency: int,
    max_tokens: int,
    label: str,
) -> list[tuple[Any, dict[str, Any]]]:
    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=max(concurrency * 2, 32), keepalive_timeout=60)
    results: list[Optional[tuple[Any, dict[str, Any]]]] = [None] * len(items)
    completed = 0
    t_start = time.perf_counter()

    async with aiohttp.ClientSession(connector=connector) as session:
        async def _worker(idx: int, item_id: Any, msgs: list[dict[str, str]]) -> None:
            nonlocal completed
            async with sem:
                res = await stream_chat_completion(
                    session=session,
                    base_url=base_url,
                    model=model,
                    messages=msgs,
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
                results[idx] = (item_id, res)
                completed += 1
                if completed % 50 == 0 or completed == len(items):
                    elapsed = time.perf_counter() - t_start
                    ok_so_far = sum(1 for r in results if r is not None and r[1].get("ok"))
                    print(
                        f"[{datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] "
                        f"[{model}][{label}] {completed}/{len(items)} done "
                        f"(ok={ok_so_far}, elapsed={elapsed:.1f}s)",
                        flush=True,
                    )

        await asyncio.gather(*(_worker(i, iid, msgs) for i, (iid, msgs) in enumerate(items)))

    return [r for r in results if r is not None]


def append_task_status(artifacts_dir: Path, model: str, task: str, status: str, detail: str) -> None:
    sf = artifacts_dir / "lm_eval" / model / "task_status.jsonl"
    sf.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts_ms": int(time.time() * 1000),
        "model": model,
        "task": task,
        "status": status,
        "detail": detail[:400],
    }
    with sf.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(rec, ensure_ascii=True) + "\n")


def write_lmeval_json(out_dir: Path, model: str, task_name: str, metrics: dict[str, Any], meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results": {task_name: metrics},
        "meta": meta,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


async def eval_ifeval(base_url: str, model: str, artifacts_dir: Path, concurrency: int) -> dict[str, Any]:
    from datasets import load_dataset
    from lm_eval.tasks.ifeval import utils as ifeval_utils

    ds = load_dataset("google/IFEval")["train"]
    items = [(i, [{"role": "user", "content": doc["prompt"]}]) for i, doc in enumerate(ds)]
    t0 = time.perf_counter()
    outs = await run_batch_prompts(base_url, model, items, concurrency=concurrency, max_tokens=2048, label="ifeval")
    dur = time.perf_counter() - t0

    out_dir = artifacts_dir / "lm_eval" / model / "ifeval"
    out_dir.mkdir(parents=True, exist_ok=True)

    p_strict, i_strict, p_loose, i_loose = [], [], [], []
    ok_cnt = 0
    trunc_cnt = 0
    retries_503 = 0

    with (out_dir / "samples.jsonl").open("w", encoding="utf-8") as fp:
        for idx, res in outs:
            doc = ds[idx]
            if res.get("ok"):
                ok_cnt += 1
            if res.get("finish_reason") == "length":
                trunc_cnt += 1
            retries_503 += int(res.get("retries_503") or 0)
            final_text = res.get("final_text", "")
            graded = ifeval_utils.process_results(doc, [final_text])
            p_strict.append(1.0 if graded["prompt_level_strict_acc"] else 0.0)
            i_strict.append(graded["inst_level_strict_acc"])
            p_loose.append(1.0 if graded["prompt_level_loose_acc"] else 0.0)
            i_loose.append(graded["inst_level_loose_acc"])
            fp.write(
                json.dumps(
                    {
                        "key": doc["key"],
                        "ok": res.get("ok"),
                        "finish_reason": res.get("finish_reason"),
                        "had_reasoning_delim": res.get("had_reasoning_delim"),
                        "prompt_level_strict": bool(graded["prompt_level_strict_acc"]),
                        "prompt_level_loose": bool(graded["prompt_level_loose_acc"]),
                        "final_len": len(final_text),
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )

    metrics = {
        "prompt_level_strict_acc,none": sum(p_strict) / len(p_strict),
        "inst_level_strict_acc,none": ifeval_utils.agg_inst_level_acc(i_strict),
        "prompt_level_loose_acc,none": sum(p_loose) / len(p_loose),
        "inst_level_loose_acc,none": ifeval_utils.agg_inst_level_acc(i_loose),
    }
    meta = {
        "n_samples": len(ds),
        "ok_200": ok_cnt,
        "truncated_length": trunc_cnt,
        "retries_503": retries_503,
        "duration_s": round(dur, 2),
    }
    write_lmeval_json(out_dir, model, "ifeval", metrics, meta)
    append_task_status(artifacts_dir, model, "ifeval", "ok", f"strict={metrics['prompt_level_strict_acc,none']:.4f}, dur={dur:.1f}s")
    print(f"[RESULT][{model}][ifeval] {json.dumps(metrics)} | {json.dumps(meta)}", flush=True)
    return metrics


def extract_python_solution(prompt_code: str, final_text: str) -> str:
    """Extract clean Python code from chat completion for EvalPlus sanitize/evaluate."""
    text = final_text.strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        code = blocks[-1].strip()
    else:
        code = text
    # If model only emitted the function body without def header, prepend prompt_code.
    if "def " not in code:
        # Ensure indentation if raw body
        body_lines = code.splitlines()
        if body_lines and not body_lines[0].startswith((" ", "\t")):
            body_lines = ["    " + ln for ln in body_lines]
        return prompt_code + "\n".join(body_lines) + "\n"
    return code


async def eval_humaneval_plus(base_url: str, model: str, artifacts_dir: Path, concurrency: int) -> dict[str, Any]:
    from evalplus.data import get_human_eval_plus

    problems = get_human_eval_plus()
    task_ids = sorted(problems.keys(), key=lambda x: int(x.split("/")[-1]))

    items: list[tuple[str, list[dict[str, str]]]] = []
    for tid in task_ids:
        prompt_code = problems[tid]["prompt"]
        user_msg = (
            "Complete the following Python function so it passes all edge-case tests. "
            "Provide the complete Python implementation (including any needed imports and the function definition) "
            "inside a single ```python code block.\n\n"
            f"```python\n{prompt_code}\n```"
        )
        items.append((tid, [{"role": "user", "content": user_msg}]))

    t0 = time.perf_counter()
    outs = await run_batch_prompts(base_url, model, items, concurrency=concurrency, max_tokens=2048, label="humaneval_plus")
    dur = time.perf_counter() - t0

    out_dir = artifacts_dir / "lm_eval" / model / "humaneval_plus"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "samples.jsonl"
    raw_meta_path = out_dir / "raw_samples.jsonl"

    ok_cnt = 0
    trunc_cnt = 0
    retries_503 = 0

    with samples_path.open("w", encoding="utf-8") as sfp, raw_meta_path.open("w", encoding="utf-8") as rfp:
        for tid, res in outs:
            if res.get("ok"):
                ok_cnt += 1
            if res.get("finish_reason") == "length":
                trunc_cnt += 1
            retries_503 += int(res.get("retries_503") or 0)
            sol = extract_python_solution(problems[tid]["prompt"], res.get("final_text", ""))
            sfp.write(json.dumps({"task_id": tid, "solution": sol}, ensure_ascii=True) + "\n")
            rfp.write(
                json.dumps(
                    {
                        "task_id": tid,
                        "ok": res.get("ok"),
                        "finish_reason": res.get("finish_reason"),
                        "had_reasoning_delim": res.get("had_reasoning_delim"),
                        "solution_len": len(sol),
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )

    py_bin = Path(sys.executable).parent
    sanitize_bin = str(py_bin / "evalplus.sanitize")
    eval_bin = str(py_bin / "evalplus.evaluate")

    sanitized_path = out_dir / "samples-sanitized.jsonl"
    san_proc = subprocess.run(
        [sanitize_bin, "--samples", str(samples_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    eval_target = sanitized_path if sanitized_path.is_file() else samples_path

    eval_proc = subprocess.run(
        [eval_bin, "--dataset", "humaneval", "--samples", str(eval_target), "--parallel", "16"],
        capture_output=True,
        text=True,
        check=False,
    )
    eval_stdout = (eval_proc.stdout or "") + "\n" + (eval_proc.stderr or "")
    (out_dir / "evalplus_evaluate.log").write_text(
        f"=== sanitize rc={san_proc.returncode} ===\n{san_proc.stdout}\n{san_proc.stderr}\n"
        f"=== evaluate rc={eval_proc.returncode} ===\n{eval_stdout}\n",
        encoding="utf-8",
    )

    # Parse official EvalPlus output:
    # humaneval (base tests)
    # pass@1: 0.xxx
    # humaneval+ (base + extra tests)
    # pass@1: 0.xxx
    base_m = re.search(r"humaneval\s*\(base tests\)\s*\n\s*pass@1:\s*([0-9.]+)", eval_stdout)
    plus_m = re.search(r"humaneval\+\s*\(base \+ extra tests\)\s*\n\s*pass@1:\s*([0-9.]+)", eval_stdout)
    metrics: dict[str, Any] = {}
    if base_m:
        metrics["humaneval_base_pass@1,none"] = float(base_m.group(1))
    if plus_m:
        metrics["humaneval_plus_pass@1,none"] = float(plus_m.group(1))

    meta = {
        "n_samples": len(task_ids),
        "ok_200": ok_cnt,
        "truncated_length": trunc_cnt,
        "retries_503": retries_503,
        "duration_s": round(dur, 2),
        "eval_rc": eval_proc.returncode,
    }
    if metrics:
        write_lmeval_json(out_dir, model, "humaneval_plus", metrics, meta)
        append_task_status(artifacts_dir, model, "humaneval_plus", "ok", json.dumps(metrics))
    else:
        append_task_status(artifacts_dir, model, "humaneval_plus", "failed", eval_stdout[-300:])
    print(f"[RESULT][{model}][humaneval_plus] {json.dumps(metrics)} | {json.dumps(meta)}", flush=True)
    return metrics


def extract_gpqa_choice(text: str) -> tuple[Optional[str], Optional[str]]:
    """Return (strict_match, flexible_extract) as '(A)'..'(D)' or None."""
    strict: Optional[str] = None
    m_strict = re.search(r"The answer is\s*\(?([A-D])\)?", text, flags=re.IGNORECASE)
    if m_strict:
        strict = f"({m_strict.group(1).upper()})"

    # Flexible extract: last parenthesized (A)-(D), or boxed/final answer letter.
    flex: Optional[str] = None
    matches = re.findall(r"\(([A-D])\)", text)
    if matches:
        flex = f"({matches[-1].upper()})"
    else:
        m_box = re.findall(r"(?:\\boxed\{|answer(?:\s+is)?[:\s*]+)\(?([A-D])\)?", text, flags=re.IGNORECASE)
        if m_box:
            flex = f"({m_box[-1].upper()})"
    return strict, flex


async def eval_gpqa_diamond(base_url: str, model: str, artifacts_dir: Path, concurrency: int) -> dict[str, Any]:
    from datasets import load_dataset
    from lm_eval.tasks.gpqa.cot_zeroshot import utils as gpqa_utils

    # Deterministic choice shuffle matching lm-eval seed=42
    random.seed(42)
    raw_ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond")["train"]
    ds = gpqa_utils.process_docs(raw_ds)

    items: list[tuple[int, list[dict[str, str]]]] = []
    for i, doc in enumerate(ds):
        prompt = (
            f"What is the correct answer to this question: {doc['Question']}\n"
            f"Choices:\n"
            f"(A) {doc['choice1']}\n"
            f"(B) {doc['choice2']}\n"
            f"(C) {doc['choice3']}\n"
            f"(D) {doc['choice4']}\n"
            "Let's think step by step, and conclude your final line with \"The answer is (X).\" where X is A, B, C, or D."
        )
        items.append((i, [{"role": "user", "content": prompt}]))

    t0 = time.perf_counter()
    outs = await run_batch_prompts(base_url, model, items, concurrency=concurrency, max_tokens=4096, label="gpqa_diamond")
    dur = time.perf_counter() - t0

    out_dir = artifacts_dir / "lm_eval" / model / "gpqa_diamond_cot_zeroshot"
    out_dir.mkdir(parents=True, exist_ok=True)

    strict_hits = 0
    flex_hits = 0
    ok_cnt = 0
    trunc_cnt = 0
    retries_503 = 0

    with (out_dir / "samples.jsonl").open("w", encoding="utf-8") as fp:
        for idx, res in outs:
            doc = ds[idx]
            target = doc["answer"]
            if res.get("ok"):
                ok_cnt += 1
            if res.get("finish_reason") == "length":
                trunc_cnt += 1
            retries_503 += int(res.get("retries_503") or 0)

            final_text = res.get("final_text", "")
            strict_pred, flex_pred = extract_gpqa_choice(final_text)
            # If truncated inside reasoning without delimiter, also check raw_text for flexible extract transparency
            if flex_pred is None and res.get("raw_text"):
                _, flex_pred = extract_gpqa_choice(res["raw_text"])

            s_ok = (strict_pred == target)
            f_ok = (flex_pred == target)
            if s_ok:
                strict_hits += 1
            if f_ok:
                flex_hits += 1

            fp.write(
                json.dumps(
                    {
                        "idx": idx,
                        "target": target,
                        "strict_pred": strict_pred,
                        "flex_pred": flex_pred,
                        "strict_ok": s_ok,
                        "flex_ok": f_ok,
                        "ok": res.get("ok"),
                        "finish_reason": res.get("finish_reason"),
                        "had_reasoning_delim": res.get("had_reasoning_delim"),
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )

    n = len(ds)
    metrics = {
        "exact_match,strict-match": strict_hits / n,
        "exact_match,flexible-extract": flex_hits / n,
    }
    meta = {
        "n_samples": n,
        "ok_200": ok_cnt,
        "truncated_length": trunc_cnt,
        "retries_503": retries_503,
        "duration_s": round(dur, 2),
    }
    write_lmeval_json(out_dir, model, "gpqa_diamond_cot_zeroshot", metrics, meta)
    append_task_status(
        artifacts_dir,
        model,
        "gpqa_diamond_cot_zeroshot",
        "ok",
        f"strict={metrics['exact_match,strict-match']:.4f}, flex={metrics['exact_match,flexible-extract']:.4f}, dur={dur:.1f}s",
    )
    print(f"[RESULT][{model}][gpqa_diamond_cot_zeroshot] {json.dumps(metrics)} | {json.dumps(meta)}", flush=True)
    return metrics


async def run_model_suite(base_url: str, model: str, artifacts_dir: Path, concurrency: int, tasks: list[str]) -> None:
    print(f"=== STARTING TIER-2 QUALITY SUITE FOR {model} (c={concurrency}, tasks={tasks}) ===", flush=True)
    sf = artifacts_dir / "lm_eval" / model / "task_status.jsonl"
    if sf.exists():
        sf.unlink()
    if "ifeval" in tasks:
        await eval_ifeval(base_url, model, artifacts_dir, concurrency=concurrency)
    if "humaneval_plus" in tasks:
        await eval_humaneval_plus(base_url, model, artifacts_dir, concurrency=concurrency)
    if "gpqa_diamond" in tasks:
        await eval_gpqa_diamond(base_url, model, artifacts_dir, concurrency=concurrency)
    print(f"=== FINISHED TIER-2 QUALITY SUITE FOR {model} ===", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--artifacts-dir", default="./artifacts")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--tasks", default="ifeval,humaneval_plus,gpqa_diamond")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    asyncio.run(
        run_model_suite(
            base_url=args.base_url,
            model=args.model,
            artifacts_dir=Path(args.artifacts_dir).resolve(),
            concurrency=args.concurrency,
            tasks=tasks,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
