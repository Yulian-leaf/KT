#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import logging
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_OUT = "/data/YCH/process_3to_finetuninged_model/code_emb/3fc_withoutdropout/20-10/mlm5-2stage"
STAGE1_CSV = os.path.join("stage1", "eval_logs.csv")
STAGE2_CSV = os.path.join("stage2", "eval_logs.csv")

STYLE_STAGE1 = {"linewidth": 2, "marker": "o"}
STYLE_STAGE2 = {"linewidth": 2, "marker": "s"}

logger = logging.getLogger("viz_auc")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
if not logger.handlers:
    logger.addHandler(handler)

def load_stage_csv(csv_path: str, stage_tag: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        logger.warning(f"未找到：{csv_path}")
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    if "stage" not in df.columns:
        df["stage"] = stage_tag
    if "epoch" not in df.columns or df["epoch"].isna().all():
        df["epoch"] = range(1, len(df) + 1)
    return df

def concat_two_stages(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    if df1.empty and df2.empty:
        return pd.DataFrame()
    df1 = df1.copy(); df2 = df2.copy()
    max_e1 = int(df1["epoch"].max()) if not df1.empty else 0
    if not df1.empty:
        df1["global_epoch"] = df1["epoch"]
    if not df2.empty:
        df2["global_epoch"] = df2["epoch"].astype(float) + max_e1
    combined = pd.concat([df1, df2], ignore_index=True)
    return combined.sort_values(by=["global_epoch", "stage"]).reset_index(drop=True)

def plot_auc(exp_dir: str, combined: pd.DataFrame):
    if "eval_auc_macro" not in combined.columns:
        logger.info(f"【跳过】{os.path.basename(exp_dir)} 没有 AUC 列")
        return
    plots_dir = os.path.join(exp_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    plt.figure(figsize=(8, 5))
    for stage, style in [("stage1", STYLE_STAGE1), ("stage2", STYLE_STAGE2)]:
        df_s = combined[combined["stage"] == stage]
        if df_s.empty: continue
        plt.plot(df_s["global_epoch"], df_s["eval_auc_macro"], label=stage, **style)

    model_name = os.path.basename(exp_dir)
    plt.xlabel("Global Epoch")
    plt.ylabel("AUC")
    plt.title(f"{model_name} — eval_auc_macro")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)

    out_path = os.path.join(plots_dir, f"{model_name}_auc.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info(f"已保存：{out_path}")

def process_experiment(exp_dir: str):
    df1 = load_stage_csv(os.path.join(exp_dir, STAGE1_CSV), "stage1")
    df2 = load_stage_csv(os.path.join(exp_dir, STAGE2_CSV), "stage2")
    if df1.empty and df2.empty:
        return
    combined = concat_two_stages(df1, df2)
    combined.to_csv(os.path.join(exp_dir, "combined_metrics.csv"), index=False)
    plot_auc(exp_dir, combined)

def main(base_out: str):
    # entries = [os.path.join(base_out, d) for d in os.listdir(base_out)
    #            if os.path.isdir(os.path.join(base_out, d))]
    # for exp_dir in sorted(entries):
    exp_dir=base_out
    logger.info(f"处理实验：{os.path.basename(exp_dir)}")
    process_experiment(exp_dir)

if __name__ == "__main__":
    # root = sys.argv[1] if len(sys.argv) > 1 else BASE_OUT
    root=BASE_OUT
    main(root)
