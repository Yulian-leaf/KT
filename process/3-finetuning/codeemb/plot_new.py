#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import logging
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/data/YCH/process_3to_finetuninged_model/three2one/3fc_splitdataset_128_3part_fgc/prompt_postExtra_3fc_dense128"
# BASE = "/data/YCH/process_3to_finetuninged_model/three2one/3fc_splitdataset_128_3part/both_postExtra_3fc_dense768"
# /data/YCH/process_3to_finetuninged_model/three2one/3fc_splitdataset_128/pebg_postExtra_2fc_dense128
# /data/YCH/process_3to_finetuninged_model/three2one/3fc_splitdataset_128/prompt_postExtra_2fc_dense128
RUNS = [
    ("stage2_epoch5",  5),
    ("stage2_epoch10", 10),
    # ("stage2_epoch15", 15),
    ("stage2_epoch20", 20),
]

STYLE = {"linewidth": 2, "marker": "o"}

logger = logging.getLogger("plot_split_auc")
logger.setLevel(logging.INFO)
h = logging.StreamHandler(sys.stdout)
h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
if not logger.handlers:
    logger.addHandler(h)


def _read_csv(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "epoch" not in df.columns or df["epoch"].isna().all():
        df["epoch"] = range(1, len(df) + 1)
    return df


def build_full_series(base_dir, start_epoch):
    """返回全局横轴 + eval/test 曲线（分别返回）"""
    # stage1
    s1_eval = _read_csv(os.path.join(base_dir, "stage1", "eval_logs.csv"))
    s1_test = _read_csv(os.path.join(base_dir, "stage1", "test_logs.csv"))
    if not s1_eval.empty:
        s1_eval = s1_eval[(s1_eval["epoch"] >= 1) & (s1_eval["epoch"] <= start_epoch)].sort_values("epoch")
    if not s1_test.empty:
        s1_test = s1_test[(s1_test["epoch"] >= 1) & (s1_test["epoch"] <= start_epoch)].sort_values("epoch")

    # stage2
    s2_dir = os.path.join(base_dir, f"stage2_epoch{start_epoch}")
    s2_eval = _read_csv(os.path.join(s2_dir, "eval_logs.csv"))
    s2_test = _read_csv(os.path.join(s2_dir, "test_logs.csv"))
    if not s2_eval.empty:
        s2_eval = s2_eval[s2_eval["epoch"].between(1, 10)].sort_values("epoch")
        s2_eval["global_epoch"] = s2_eval["epoch"] + start_epoch
    if not s2_test.empty:
        s2_test = s2_test[s2_test["epoch"].between(1, 10)].sort_values("epoch")
        s2_test["global_epoch"] = s2_test["epoch"] + start_epoch

    # 横轴
    x_stage1 = list(range(1, start_epoch + 1))
    len_s2 = max(
        int(s2_eval["epoch"].max()) if not s2_eval.empty else 0,
        int(s2_test["epoch"].max()) if not s2_test.empty else 0,
    )
    x_stage2 = [start_epoch + i for i in range(1, len_s2 + 1)]
    x = x_stage1 + x_stage2

    # y_eval
    y_eval = None
    if not s1_eval.empty or not s2_eval.empty:
        y_eval = []
        if not s1_eval.empty and "eval_auc_macro" in s1_eval.columns:
            s1_map = dict(zip(s1_eval["epoch"].astype(int), s1_eval["eval_auc_macro"].astype(float)))
            y_eval.extend([s1_map.get(ep, float("nan")) for ep in x_stage1])
        else:
            y_eval.extend([float("nan")] * len(x_stage1))
        if not s2_eval.empty and "eval_auc_macro" in s2_eval.columns:
            y_eval.extend(list(s2_eval["eval_auc_macro"].astype(float)))
        else:
            y_eval.extend([float("nan")] * len(x_stage2))

    # y_test
    y_test = None
    if not s1_test.empty or not s2_test.empty:
        y_test = []
        if not s1_test.empty and "test_auc_macro" in s1_test.columns:
            s1_map = dict(zip(s1_test["epoch"].astype(int), s1_test["test_auc_macro"].astype(float)))
            y_test.extend([s1_map.get(ep, float("nan")) for ep in x_stage1])
        else:
            y_test.extend([float("nan")] * len(x_stage1))
        if not s2_test.empty and "test_auc_macro" in s2_test.columns:
            y_test.extend(list(s2_test["test_auc_macro"].astype(float)))
        else:
            y_test.extend([float("nan")] * len(x_stage2))

    return x, y_eval, y_test


def plot_one_curve(x, y, out_path, label, start_epoch):
    if y is None:
        return
    plt.figure(figsize=(9, 5))
    plt.plot(x, y, label=label, **STYLE)
    plt.axvline(start_epoch, linestyle="--", alpha=0.4)  # stage1→stage2 分界
    plt.xlabel("Global Epoch")
    plt.ylabel("AUC")
    plt.title(f"{os.path.basename(os.path.dirname(out_path))} — {label}")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info(f"已保存：{out_path}")


def process_one(base, run_name, start_epoch):
    x, y_eval, y_test = build_full_series(base, start_epoch)
    s2_dir = os.path.join(base, run_name)
    plots_dir = os.path.join(s2_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    if y_eval is not None:
        out_path = os.path.join(plots_dir, f"{run_name}_eval_auc.png")
        plot_one_curve(x, y_eval, out_path, "eval_auc_macro", start_epoch)
    if y_test is not None:
        out_path = os.path.join(plots_dir, f"{run_name}_test_auc.png")
        plot_one_curve(x, y_test, out_path, "test_auc_macro", start_epoch)


def main(base):
    for run_name, start_epoch in RUNS:
        process_one(base, run_name, start_epoch)


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else BASE
    main(base)
