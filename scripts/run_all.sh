#!/usr/bin/env bash
# ============================================================
# run_all.sh — 集群一键训练流程
# 任务生成 → SFT 冷启动 → GRPO 训练 → 训前训后评测
# ============================================================
set -e
cd "$(dirname "$0")/.."
echo "项目根目录: $(pwd)"

echo ""
echo "============================================================"
echo "  [0/5] 环境检查"
echo "============================================================"
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"

# ---- 1. 依赖 ----
if [ "$1" != "--no-install" ]; then
    echo ""
    echo "  [1/5] 安装依赖"
    pip install -r requirements.txt
fi

# ---- 2. 任务数据 ----
echo ""
echo "============================================================"
echo "  [2/5] 生成任务数据集"
echo "============================================================"
python tasks/bug_dataset.py --num-train 500 --num-eval 50

# ---- 3. SFT 冷启动 ----
echo ""
echo "============================================================"
echo "  [3/5] SFT 冷启动数据生成"
echo "============================================================"
python train/sft_cold_start.py --task-file tasks/data/train.jsonl --output tasks/data/sft.jsonl --num 500
echo "[提示] SFT 数据已生成，可用 transformers Trainer 或 trl SFTTrainer 训练。"
echo "       本脚本跳过 SFT 训练（如需，单独运行 SFTTrainer）。"

# ---- 4. Baseline 评测 ----
echo ""
echo "============================================================"
echo "  [4/5] Baseline 评测（训前）"
echo "============================================================"
BASELINE="Qwen/Qwen2.5-0.5B-Instruct"
python eval/evaluate.py --model "$BASELINE" --task-file tasks/data/eval.jsonl \
    --output results/baseline_metrics.json || echo "[warn] baseline 评测失败"

# ---- 5. GRPO 训练 ----
echo ""
echo "============================================================"
echo "  [5/5] GRPO 训练"
echo "============================================================"
python train/grpo_train.py --config configs/default.yaml

# ---- 训后评测 ----
echo ""
echo "============================================================"
echo "  训后评测 + 对比"
echo "============================================================"
AFTER=$(python -c "import yaml; print(yaml.safe_load(open('configs/default.yaml'))['grpo']['output_dir'])")
python eval/evaluate.py --model "$AFTER" --task-file tasks/data/eval.jsonl \
    --baseline-model "$BASELINE" --output results/after_metrics.json || echo "[warn] 训后评测失败"

echo ""
echo "============================================================"
echo "  ✅ 全流程完成"
echo "============================================================"
echo "训练产出: $AFTER"
echo "评测结果: results/baseline_metrics.json + results/after_metrics.json"
