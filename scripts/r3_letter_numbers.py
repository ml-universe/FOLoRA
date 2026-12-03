# -*- coding: utf-8 -*-
"""汇总 R1-3 的四组验证集选择结果，供正文/回复信填数（不手打数字）。

读四个 JSON：
    reports/val_selection.json                     CIFAR-100 / FOLoRA
    reports/val_selection_ewc_cifar100.json        CIFAR-100 / EWC-LoRA
    reports/val_selection_folora_v2_imagenetr.json ImageNet-R / FOLoRA
    reports/val_selection_ewc_imagenetr.json       ImageNet-R / EWC-LoRA

输出每组的：选中 λ、按 seed 的选择、各候选的 held-out/test 均值±std、
以及「选中 λ 在全量训练数据上的测试均值」——后者从实验目录里的
results.json 现算（与验证集跑的 90% 数据区分开）。

用法：
    py -3.11 -m scripts.r3_letter_numbers
    py -3.11 -m scripts.r3_letter_numbers --json   # 机器可读
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

GROUPS = [
    ("CIFAR-100", "FOLoRA", "valsel_l{lam:g}_k64",
     "reports/val_selection.json", "cifar100", "folora_v2"),
    ("CIFAR-100", "EWC-LoRA", "valsel_ewc_l{lam:g}",
     "reports/val_selection_ewc_cifar100.json", "cifar100", "ewc"),
    ("ImageNet-R", "FOLoRA", "valsel_l{lam:g}_k64",
     "reports/val_selection_folora_v2_imagenetr.json", "imagenetr", "folora_v2"),
    ("ImageNet-R", "EWC-LoRA", "valsel_ewc_l{lam:g}",
     "reports/val_selection_ewc_imagenetr.json", "imagenetr", "ewc"),
]


def full_data_test_mean(bench: str, method: str, tag: str) -> float | None:
    """全量训练数据下该 tag 的测试均值，取自 reports/ncm/（NCM 口径，与主表一致）。

    不要读 experiments/.../results.json 的 final_acc_cil：那里存的是**分类头**
    准确率（head-acc 陷阱，数值约为 NCM 的 1/10）。文件名为
    `<method>__<tag>__seed<k>.json`，取 final_acc_cil（NCM 口径）。
    """
    vals = []
    for p in sorted(Path("reports/ncm", bench).glob(f"{method}__{tag}__seed*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        v = d.get("final_acc_cil")
        if v is not None:
            vals.append(float(v) * 100)
    return statistics.mean(vals) if vals else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    out = []
    missing = []
    for bench, method, tag_tpl, path, bdir, mdir in GROUPS:
        p = Path(path)
        if not p.exists():
            missing.append(path)
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        by = d.get("by_lambda", {})
        if not by:
            missing.append(path + " (尚无 by_lambda 汇总)")
            continue
        row = {
            "benchmark": bench, "method": method,
            "selected": d["selected_lambda"],
            "per_seed": d.get("per_seed_pick", {}),
            "candidates": {},
            "full_data_test": {},
        }
        for lam, r in by.items():
            row["candidates"][lam] = {
                "n": r["n"],
                "val": round(r["val_mean"] * 100, 2),
                "val_sd": round(r["val_std"] * 100, 2),
                "test": round(r["test_mean"] * 100, 2),
                "test_sd": round(r["test_std"] * 100, 2),
            }
            tag = tag_tpl.format(lam=float(lam))
            ft = full_data_test_mean(bdir, mdir, tag)
            # 全量主表 tag：FOLoRA 是 v2f_l{lam}_k64，EWC 是 default/ewc_lam{lam}
            if ft is None:
                alt = (f"v2f_l{float(lam):g}_k64" if method == "FOLoRA"
                       else f"ewc_lam{float(lam):g}")
                ft = full_data_test_mean(bdir, mdir, alt)
                row["full_data_test"][lam] = {"tag": alt, "acc_cil_head": ft}
            else:
                row["full_data_test"][lam] = {"tag": tag, "acc_cil_head": ft}
        out.append(row)

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    for row in out:
        print(f"\n=== {row['benchmark']} / {row['method']} ===")
        print(f"selected λ = {row['selected']}; per-seed = {row['per_seed']}")
        for lam, c in row["candidates"].items():
            print(f"  λ={lam:>4}: n={c['n']} val={c['val']:.2f}±{c['val_sd']:.2f} "
                  f"test={c['test']:.2f}±{c['test_sd']:.2f}   "
                  f"full-data acc_cil head={row['full_data_test'][lam]['acc_cil_head']}")
    if missing:
        print("\n缺少/未完成：")
        for m in missing:
            print("  -", m)


if __name__ == "__main__":
    main()
