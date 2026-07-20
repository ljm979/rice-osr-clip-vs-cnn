# -*- coding: utf-8 -*-
"""
主实验入口 —— 按顺序运行所有实验阶段

用法:
  python run_all.py              # 运行全部
  python run_all.py --phase 1    # 仅数据预处理
  python run_all.py --phase 3    # 仅基线实验
  python run_all.py --phase 4    # 仅微调实验
  python run_all.py --phase 5    # 仅语义距离实验
"""

import sys
import argparse

STAGES = {
    1: ("数据预处理", "data_prepare"),
    3: ("冻结 CLIP 基线实验 (2×3 因子)", "experiment_baseline"),
    4: ("微调 CLIP 实验 (2×3 因子)", "experiment_finetune"),
    5: ("语义距离梯度实验", "experiment_semantic"),
}


def run_stage(num):
    name, mod = STAGES[num]
    print(f"\n{'#'*60}")
    print(f"# Phase {num}: {name}")
    print(f"{'#'*60}")
    if num == 1:
        import data_prepare
    elif num == 3:
        from experiment_baseline import run_full_baseline
        run_full_baseline()
    elif num == 4:
        from experiment_finetune import run_full_finetune_experiment
        run_full_finetune_experiment()
    elif num == 5:
        from experiment_semantic import run_semantic_gradient
        run_semantic_gradient()


def main():
    parser = argparse.ArgumentParser(description="CLIP Rice Disease OSR Experiment")
    parser.add_argument("--phase", type=int, choices=[1, 3, 4, 5, 0], default=0,
                       help="Run specific phase (0=all)")
    parser.add_argument("--from-phase", type=int, choices=[1, 3, 4, 5], default=1,
                       help="Start from this phase and run all subsequent")
    args = parser.parse_args()

    if args.phase == 0:
        # 按序运行全部
        phases = sorted(STAGES.keys())
        if args.from_phase > 1:
            phases = [p for p in phases if p >= args.from_phase]
        for p in phases:
            run_stage(p)
    else:
        run_stage(args.phase)

    print(f"\n{'#'*60}")
    print(f"# ✅ 实验完成")
    print(f"# 结果保存在: experiment/output/")
    print(f"{'#'*60}")


if __name__ == "__main__":
    main()
