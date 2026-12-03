# -*- coding: utf-8 -*-
"""R1-3 的验证集选择队列：两种方法 × 两个基准，共 39 个 run。

**协议必须与主表一致**：adapter 秩 r=16、α=16、5 epochs、batch 32、
Fisher top-k=64（FOLoRA）。2026-12-02 上午发现 ``scripts/val_select.py``
的旧默认 ``--lora_rank 64`` 把「adapter 秩」和「Fisher top-k=64」混为一谈
（主实验 ``run_lambda_grid.RANK = 16``），因此本轮全部按 r=16 重跑；旧的
``valsel_l*_k64`` / ``valsel_ewc_l*`` 目录保留为历史，不删、不引用。

四个步骤彼此独立，JSON 各自落盘；某一步失败不阻止后面的步骤。每步内部
``val_select`` 会按 (λ, seed) 断点续跑。
"""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime

STEPS = [
    # (benchmark, method, lambdas, out)
    ("cifar100", "folora_v2", [1, 3, 10], "reports/val_selection.json"),
    ("cifar100", "ewc", [100, 300, 1000, 3000],
     "reports/val_selection_ewc_cifar100.json"),
    ("imagenetr", "folora_v2", [1, 3, 10],
     "reports/val_selection_folora_v2_imagenetr.json"),
    ("imagenetr", "ewc", [100, 300, 1000],
     "reports/val_selection_ewc_imagenetr.json"),
]

IDLE_SECONDS = 300
POLL_SECONDS = 120


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def gpu_idle_seconds() -> int:
    """返回 GPU 上训练进程持续为 0 的秒数（粗判：查 python 命令行）。"""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' "
             "-and $_.CommandLine -match "
             "'run_lambda_grid|run_single|val_select' } | Measure-Object).Count"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=60)
        n = int((out.stdout or "0").strip() or 0)
    except Exception:
        n = 0
    return 0 if n else POLL_SECONDS


def wait_idle() -> None:
    streak = 0
    while streak < IDLE_SECONDS:
        streak = streak + POLL_SECONDS if gpu_idle_seconds() else 0
        log(f"训练进程状态：{'空闲' if streak else '占用'}，累计空闲 {streak}s")
        time.sleep(POLL_SECONDS)


def main() -> None:
    wait_idle()
    log("GPU 已空闲 5 分钟，开始 R1-3 队列")
    failures = []
    for i, (bench, method, lams, out) in enumerate(STEPS, 1):
        cmd = [sys.executable, "-m", "scripts.val_select",
               "--benchmark", bench, "--method", method,
               "--lambdas", *[str(x) for x in lams],
               "--seeds", "0", "1", "2", "--lora_rank", "16", "--out", out]
        log(f"---- 步骤 {i}/{len(STEPS)} ----")
        log("RUN " + " ".join(cmd[1:]))
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            failures.append((out, rc))
            log(f"步骤 {i} 失败 rc={rc}，继续下一步")
    if failures:
        log(f"完成，但有 {len(failures)} 步失败：{failures}")
        sys.exit(1)
    log("全部完成")


if __name__ == "__main__":
    main()
