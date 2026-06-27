# OPSD项目8卡3090完整复现计划

## 一、资源评估与适配策略

### 1.1 硬件资源对比

| 资源 | 原论文配置 | 你的配置 | 差异分析 |
|------|-----------|---------|---------|
| **GPU型号** | H100/A100 | RTX 3090 | 计算性能差10-14倍 |
| **显存** | 80GB | 24GB | 需减小3-4倍batch |
| **GPU数量** | 4-8卡 | 8卡 | 数量足够 |
| **BF16支持** | 原生 | 支持 | 3090是Ampere架构 |
| **Flash Attention** | 支持 | 需检查版本 | 可能需要降级 |
| **NVLink** | 支持 | 不支持 | 通信效率低 |

### 1.2 显存预算分析

**Qwen3-1.7B模型显存估算**：

```
模型参数：1.7B × 2 bytes (bf16) = 3.4GB
LoRA参数：约200M × 2 bytes = 0.4GB
优化器状态（ZeRO-2）：约2GB/卡
激活值（gradient checkpointing）：约4-6GB
vLLM推理：约6-8GB
─────────────────────────────
总计：约16-18GB/卡（安全范围内）
```

**Qwen3-4B模型显存估算**：

```
模型参数：4B × 2 bytes (bf16) = 8GB
LoRA参数：约400M × 2 bytes = 0.8GB
优化器状态（ZeRO-2）：约4GB/卡
激活值（gradient checkpointing）：约8-10GB
vLLM推理：约10-12GB
─────────────────────────────
总计：约22-24GB/卡（接近极限！）
```

### 1.3 关键适配策略

| 问题 | 解决方案 | 影响 |
|------|---------|------|
| 显存不足 | 减小batch size + gradient accumulation | 训练时间增加 |
| 计算慢 | 使用gradient checkpointing | 显存换时间 |
| 通信慢 | 使用ZeRO-2而非ZeRO-3 | 显存换通信 |
| vLLM显存 | 降低gpu_memory_utilization | 推理速度降低 |
| Flash Attention | 检查版本兼容性 | 可能需要降级 |

---

## 二、环境配置计划

### 2.1 Step 1：基础环境检查（30分钟）

```bash
# 检查GPU信息
nvidia-smi

# 检查CUDA版本
nvcc --version

# 检查Python版本
python --version

# 检查PyTorch是否支持CUDA
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### 2.2 Step 2：创建Conda环境（30分钟）

```bash
# 创建环境
conda create -n opsd python=3.10 -y
conda activate opsd

# 安装PyTorch（根据CUDA版本选择）
# CUDA 11.8
pip install torch==2.8.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch==2.8.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装核心依赖
pip install accelerate==1.11.0
pip install transformers==4.57.1
pip install trl==0.26.0
pip install datasets==3.6.0
pip install deepspeed==0.18.2
pip install peft==0.17.1
pip install bitsandbytes==0.48.2
pip install wandb==0.22.3

# 安装flash-attention（3090兼容版本）
# 检查CUDA和PyTorch版本后选择合适的flash-attention版本
pip install flash-attn==2.3.6 --no-build-isolation

# 安装其他依赖
pip install xformers==0.0.23
pip install triton==2.1.0
pip install einops==0.8.1
pip install safetensors==0.5.3
pip install sentencepiece==0.1.99
pip install tiktoken==0.9.0
pip install math-verify==0.8.0
```

### 2.3 Step 3：验证环境（15分钟）

```bash
# 验证flash-attention
python -c "from flash_attn import flash_attn_func; print('Flash Attention OK')"

# 验证deepspeed
python -c "import deepspeed; print('DeepSpeed OK')"

# 验证vLLM
python -c "import vllm; print('vLLM OK')"

# 验证peft
python -c "import peft; print('PEFT OK')"
```

---

## 三、数据准备计划

### 3.1 Step 1：下载数据集（30分钟）

```bash
# 下载OpenThoughts数学数据集
# 使用HuggingFace镜像（如果需要）
export HF_ENDPOINT=https://hf-mirror.com

# 下载数据集
python -c "
from datasets import load_dataset
dataset = load_dataset('siyanzhao/Openthoughts_math_30k_opsd')
print(f'Dataset size: {len(dataset[\"train\"])}')
print(f'Sample: {dataset[\"train\"][0]}')
"

# 保存到本地
python -c "
from datasets import load_dataset
dataset = load_dataset('siyanzhao/Openthoughts_math_30k_opsd')
dataset.save_to_disk('./data/openthoughts_math_30k')
print('Dataset saved to ./data/openthoughts_math_30k')
"
```

### 3.2 Step 2：数据预处理检查（15分钟）

```python
# 检查数据格式
from datasets import load_from_disk

dataset = load_from_disk('./data/openthoughts_math_30k')
sample = dataset['train'][0]

print("数据字段：")
print(f"  - problem: {sample['problem'][:100]}...")
print(f"  - solution: {sample['solution'][:100]}...")
print(f"  - problem长度: {len(sample['problem'])}")
print(f"  - solution长度: {len(sample['solution'])}")

# 检查数据质量
import statistics
problem_lengths = [len(s['problem']) for s in dataset['train']]
solution_lengths = [len(s['solution']) for s in dataset['train']]

print(f"\n数据统计：")
print(f"  - 平均problem长度: {statistics.mean(problem_lengths):.0f}")
print(f"  - 平均solution长度: {statistics.mean(solution_lengths):.0f}")
print(f"  - 最长solution: {max(solution_lengths)}")
```

### 3.3 Step 3：下载评估数据集（30分钟）

```bash
# 下载AIME 2024
python -c "
from datasets import load_dataset
dataset = load_dataset('HuggingFaceH4/aime_2024', split='train')
print(f'AIME 2024: {len(dataset)} problems')
"

# 下载AIME 2025
python -c "
from datasets import load_dataset
dataset = load_dataset('yentinglin/aime_2025', split='train')
print(f'AIME 2025: {len(dataset)} problems')
"

# 下载HMMT 2025
python -c "
from datasets import load_dataset
dataset = load_dataset('MathArena/hmmt_feb_2025', split='train')
print(f'HMMT 2025: {len(dataset)} problems')
"
```

---

## 四、模型下载计划

### 4.1 Step 1：下载Qwen3-1.7B（主实验模型）

```bash
# 使用HuggingFace镜像下载
export HF_ENDPOINT=https://hf-mirror.com

# 下载模型
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = 'Qwen/Qwen3-1.7B'
save_path = './models/Qwen3-1.7B'

# 下载tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.save_pretrained(save_path)

# 下载模型
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype='auto',
    trust_remote_code=True
)
model.save_pretrained(save_path)

print(f'Model saved to {save_path}')
"

# 验证模型
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained('./models/Qwen3-1.7B', torch_dtype='auto')
tokenizer = AutoTokenizer.from_pretrained('./models/Qwen3-1.7B')

print(f'Model loaded successfully')
print(f'Model dtype: {model.dtype}')
print(f'Model device: {model.device}')
"
```

### 4.2 Step 2：下载Qwen3-4B（可选，用于对比实验）

```bash
# 下载Qwen3-4B（如果显存允许）
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = 'Qwen/Qwen3-4B'
save_path = './models/Qwen3-4B'

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.save_pretrained(save_path)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype='auto',
    trust_remote_code=True
)
model.save_pretrained(save_path)

print(f'Model saved to {save_path}')
"
```

---

## 五、训练复现计划

### 5.1 阶段1：SFT基线复现（2-3小时）

**目标**：验证环境配置正确，复现SFT基线结果

**配置文件**：`scripts/run_sft_3090.sh`

```bash
#!/bin/bash
# SFT基线训练 - 3090适配版本

accelerate launch \
    --config_file accelerate_3090.yaml \
    --num_processes 8 \
    --gradient_accumulation_steps 4 \
    --main_process_port 12949 \
    sft_train.py \
    --model_name_or_path ./models/Qwen3-1.7B \
    --learning_rate 5e-6 \
    --max_grad_norm 0.1 \
    --per_device_train_batch_size 2 \
    --gradient_checkpointing \
    --gradient_accumulation_steps 4 \
    --output_dir ./output/sft_3090 \
    --run_config sft_3090_baseline \
    --num_train_epochs 1 \
    --max_seq_length 4096 \
    --save_steps 50 \
    --logging_steps 5 \
    --attn_implementation flash_attention_2 \
    --torch_dtype bfloat16 \
    --use_peft \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --wandb_project OPSD-3090
```

**验证指标**：
- 训练loss是否正常下降
- 显存使用是否在24GB以内
- 训练速度是否可接受

### 5.2 阶段2：GRPO基线复现（4-6小时）

**目标**：复现GRPO基线，理解RL训练的挑战

**配置文件**：`scripts/run_grpo_3090.sh`

```bash
#!/bin/bash
# GRPO基线训练 - 3090适配版本

accelerate launch \
    --config_file accelerate_3090.yaml \
    --num_processes 8 \
    --gradient_accumulation_steps 8 \
    --main_process_port 19346 \
    grpo_train.py \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --model_name_or_path ./models/Qwen3-1.7B \
    --output_dir ./output/grpo_3090 \
    --run_config grpo_3090_baseline \
    --num_train_epochs 1 \
    --num_iterations 2 \
    --gradient_checkpointing \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --max_prompt_length 2048 \
    --max_completion_length 4096 \
    --num_generations 4 \
    --temperature 1.2 \
    --use_vllm \
    --use_peft \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.4 \
    --logging_steps 10 \
    --save_steps 50 \
    --beta 0.0 \
    --loss_type grpo \
    --scale_rewards group \
    --wandb_project OPSD-3090
```

**关键调整**：
- `num_generations`: 8→4（减少采样数量）
- `max_completion_length`: 16000→4096（减少生成长度）
- `vllm_gpu_memory_utilization`: 0.6→0.4（减少vLLM显存占用）
- `gradient_accumulation_steps`: 4→8（补偿batch size减小）

**验证指标**：
- 是否出现Reward Collapse
- 训练是否稳定
- 性能是否符合预期

### 5.3 阶段3：OPSD主实验复现（2-3小时）

**目标**：复现OPSD核心结果

**配置文件**：`scripts/run_opsd_1b_3090.sh`

```bash
#!/bin/bash
# OPSD主实验训练 - 3090适配版本

accelerate launch \
    --config_file accelerate_3090.yaml \
    --num_processes 8 \
    --gradient_accumulation_steps 4 \
    --main_process_port 12949 \
    opsd_train.py \
    --model_name_or_path ./models/Qwen3-1.7B \
    --learning_rate 5e-6 \
    --max_grad_norm 0.1 \
    --per_device_train_batch_size 2 \
    --gradient_checkpointing \
    --gradient_accumulation_steps 4 \
    --output_dir ./output/opsd_3090 \
    --run_config opsd_3090_gen1024_fixteacher \
    --num_train_epochs 30 \
    --max_completion_length 1024 \
    --save_steps 25 \
    --logging_steps 2 \
    --attn_implementation flash_attention_2 \
    --torch_dtype bfloat16 \
    --max_length 8192 \
    --beta 0 \
    --use_vllm \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.4 \
    --vllm_tensor_parallel_size 1 \
    --use_peft \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --temperature 1.1 \
    --top_p 0.95 \
    --top_k 20 \
    --lmbda 1 \
    --fixed_teacher \
    --jsd_token_clip 0.05 \
    --wandb_project OPSD-3090
```

**关键调整**：
- `per_device_train_batch_size`: 4→2（减少batch size）
- `max_length`: 20000→8192（减少序列长度）
- `vllm_gpu_memory_utilization`: 0.6→0.4（减少vLLM显存占用）
- `gradient_accumulation_steps`: 2→4（补偿batch size减小）

**验证指标**：
- AIME24/25/HMMT25性能是否接近论文结果
- 收敛速度是否符合预期
- 是否出现训练不稳定

### 5.4 阶段4：消融实验复现（4-6小时）

**目标**：验证关键设计选择的有效性

**实验列表**：

| 实验 | 配置 | 预期时间 | 目的 |
|------|------|---------|------|
| 无KL Clipping | `--jsd_token_clip 0` | 2小时 | 验证clipping必要性 |
| Reverse KL | `--beta 1` | 2小时 | 对比不同散度 |
| JSD | `--beta 0.5` | 2小时 | 对比JSD效果 |
| Dynamic Teacher | 去掉`--fixed_teacher` | 2小时 | 验证固定教师效果 |

**配置文件示例**：`scripts/run_opsd_ablation_3090.sh`

```bash
#!/bin/bash
# OPSD消融实验 - 3090适配版本

# 实验1：无KL Clipping
accelerate launch \
    --config_file accelerate_3090.yaml \
    --num_processes 8 \
    --gradient_accumulation_steps 4 \
    --main_process_port 12949 \
    opsd_train.py \
    --model_name_or_path ./models/Qwen3-1.7B \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 2 \
    --gradient_checkpointing \
    --output_dir ./output/opsd_ablation_no_clip \
    --run_config opsd_no_clip \
    --num_train_epochs 30 \
    --max_completion_length 1024 \
    --max_length 8192 \
    --beta 0 \
    --use_vllm \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.4 \
    --use_peft \
    --fixed_teacher \
    --jsd_token_clip 0 \
    --wandb_project OPSD-Ablation

# 实验2：Reverse KL
accelerate launch \
    --config_file accelerate_3090.yaml \
    --num_processes 8 \
    --gradient_accumulation_steps 4 \
    --main_process_port 12950 \
    opsd_train.py \
    --model_name_or_path ./models/Qwen3-1.7B \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 2 \
    --gradient_checkpointing \
    --output_dir ./output/opsd_ablation_reverse_kl \
    --run_config opsd_reverse_kl \
    --num_train_epochs 30 \
    --max_completion_length 1024 \
    --max_length 8192 \
    --beta 1 \
    --use_vllm \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.4 \
    --use_peft \
    --fixed_teacher \
    --jsd_token_clip 0.05 \
    --wandb_project OPSD-Ablation
```

---

## 六、评估复现计划

### 6.1 Step 1：配置评估环境（30分钟）

**配置文件**：`eval/run_eval_3090.sh`

```bash
#!/bin/bash
# 评估脚本 - 3090适配版本

BASE_MODEL="./models/Qwen3-1.7B"
EXP_DIR="./output/opsd_3090"

# 评估基线模型
CUDA_VISIBLE_DEVICES=0,1 python eval/evaluate_math.py \
    --base_model "$BASE_MODEL" \
    --dataset "aime24" \
    --val_n 6 \
    --temperature 1.0 \
    --tensor_parallel_size 2 \
    --gpu_memory_utilization 0.8 \
    --max_model_len 16384

# 评估训练后的checkpoint
for step in 25 50 75 100; do
    CUDA_VISIBLE_DEVICES=0,1 python eval/evaluate_math.py \
        --base_model "$BASE_MODEL" \
        --dataset "aime24" \
        --val_n 6 \
        --temperature 1.0 \
        --tensor_parallel_size 2 \
        --gpu_memory_utilization 0.8 \
        --max_model_len 16384 \
        --checkpoint_dir "$EXP_DIR/checkpoint-$step"
done
```

**关键调整**：
- `val_n`: 12→6（减少采样数量，节省时间）
- `tensor_parallel_size`: 4→2（适配3090显存）
- `gpu_memory_utilization`: 0.9→0.8（留更多显存余量）
- `max_model_len`: 40960→16384（减少上下文长度）

### 6.2 Step 2：批量评估脚本

**配置文件**：`eval/run_eval_all_3090.sh`

```bash
#!/bin/bash
# 批量评估所有checkpoint - 3090适配版本

BASE_MODEL="./models/Qwen3-1.7B"
EXPERIMENTS=(
    "output/opsd_3090"
    "output/sft_3090"
    "output/grpo_3090"
)

DATASETS=("aime24" "aime25" "hmmt25")

for exp in "${EXPERIMENTS[@]}"; do
    echo "Evaluating experiment: $exp"
    
    for dataset in "${DATASETS[@]}"; do
        echo "  Dataset: $dataset"
        
        # 评估基线
        CUDA_VISIBLE_DEVICES=0,1 python eval/evaluate_math.py \
            --base_model "$BASE_MODEL" \
            --dataset "$dataset" \
            --val_n 6 \
            --temperature 1.0 \
            --tensor_parallel_size 2 \
            --gpu_memory_utilization 0.8 \
            --max_model_len 16384 \
            --output_file "eval_results/${exp##*/}_${dataset}_base.json"
        
        # 评估checkpoint
        for step in 25 50 75 100; do
            if [ -d "$exp/checkpoint-$step" ]; then
                CUDA_VISIBLE_DEVICES=0,1 python eval/evaluate_math.py \
                    --base_model "$BASE_MODEL" \
                    --dataset "$dataset" \
                    --val_n 6 \
                    --temperature 1.0 \
                    --tensor_parallel_size 2 \
                    --gpu_memory_utilization 0.8 \
                    --max_model_len 16384 \
                    --checkpoint_dir "$exp/checkpoint-$step" \
                    --output_file "eval_results/${exp##*/}_${dataset}_step${step}.json"
            fi
        done
    done
done
```

### 6.3 Step 3：结果分析脚本

**配置文件**：`eval/analyze_results.py`

```python
#!/usr/bin/env python3
"""
分析评估结果，生成对比表格
"""

import json
import os
from pathlib import Path

def load_results(results_dir):
    """加载所有评估结果"""
    results = {}
    
    for file_path in Path(results_dir).glob("*.json"):
        with open(file_path, 'r') as f:
            data = json.load(f)
            
            # 解析文件名
            filename = file_path.stem
            parts = filename.split('_')
            
            exp_name = parts[0]
            dataset = parts[1]
            checkpoint = parts[2] if len(parts) > 2 else 'base'
            
            if exp_name not in results:
                results[exp_name] = {}
            if dataset not in results[exp_name]:
                results[exp_name][dataset] = {}
            
            results[exp_name][dataset][checkpoint] = data.get('average_at_n_pct', 0)
    
    return results

def print_comparison_table(results):
    """打印对比表格"""
    print("\n" + "="*80)
    print("实验结果对比")
    print("="*80)
    
    # 表头
    experiments = sorted(results.keys())
    datasets = sorted(set(d for exp in results.values() for d in exp.keys()))
    
    print(f"{'实验':<20}", end="")
    for dataset in datasets:
        print(f"{dataset:<15}", end="")
    print()
    print("-"*80)
    
    # 数据行
    for exp in experiments:
        print(f"{exp:<20}", end="")
        for dataset in datasets:
            if dataset in results[exp]:
                # 获取最佳checkpoint结果
                best_score = max(results[exp][dataset].values())
                print(f"{best_score:<15.2f}", end="")
            else:
                print(f"{'N/A':<15}", end="")
        print()
    
    print("="*80)

if __name__ == "__main__":
    results_dir = "eval_results"
    
    if not os.path.exists(results_dir):
        print(f"结果目录不存在: {results_dir}")
        exit(1)
    
    results = load_results(results_dir)
    print_comparison_table(results)
```

---

## 七、时间规划与里程碑

### 7.1 总体时间规划

| 阶段 | 任务 | 预计时间 | 累计时间 |
|------|------|---------|---------|
| **Day 1** | 环境配置+数据准备 | 3小时 | 3小时 |
| **Day 1** | 模型下载 | 1小时 | 4小时 |
| **Day 2** | SFT基线复现 | 3小时 | 7小时 |
| **Day 2** | GRPO基线复现 | 5小时 | 12小时 |
| **Day 3** | OPSD主实验复现 | 3小时 | 15小时 |
| **Day 3** | 评估+结果分析 | 3小时 | 18小时 |
| **Day 4** | 消融实验 | 6小时 | 24小时 |
| **Day 4** | 最终结果整理 | 2小时 | 26小时 |

**总计**：约4天，26小时（包含等待时间）

### 7.2 里程碑检查点

**里程碑1：环境配置完成** ✅
- [ ] Conda环境创建成功
- [ ] 所有依赖安装成功
- [ ] GPU信息正确识别
- [ ] Flash Attention可用

**里程碑2：数据准备完成** ✅
- [ ] 训练数据集下载成功
- [ ] 评估数据集下载成功
- [ ] 数据格式验证通过
- [ ] 数据质量检查通过

**里程碑3：模型下载完成** ✅
- [ ] Qwen3-1.7B下载成功
- [ ] 模型加载验证通过
- [ ] 显存使用估算正确

**里程碑4：SFT基线复现** ✅
- [ ] 训练loss正常下降
- [ ] 显存使用在24GB以内
- [ ] 训练速度可接受
- [ ] 评估结果符合预期

**里程碑5：GRPO基线复现** ✅
- [ ] 训练正常启动
- [ ] 是否出现Reward Collapse
- [ ] 训练是否稳定
- [ ] 性能是否符合预期

**里程碑6：OPSD主实验复现** ✅
- [ ] 训练正常启动
- [ ] 收敛速度符合预期
- [ ] AIME24/25/HMMT25性能接近论文
- [ ] 无训练不稳定现象

**里程碑7：消融实验完成** ✅
- [ ] 所有消融实验完成
- [ ] 结果符合预期趋势
- [ ] 关键设计选择验证通过

**里程碑8：最终结果整理** ✅
- [ ] 所有评估完成
- [ ] 结果对比表格生成
- [ ] 复现报告撰写完成

---

## 八、故障排查指南

### 8.1 常见问题与解决方案

**问题1：显存不足（OOM）**

```
症状：RuntimeError: CUDA out of memory
原因：batch size太大或模型太大
解决方案：
1. 减小per_device_train_batch_size（4→2→1）
2. 启用gradient_checkpointing
3. 减小max_length（20000→8192→4096）
4. 使用ZeRO-2而非ZeRO-3
5. 减小vllm_gpu_memory_utilization（0.6→0.4）
```

**问题2：Flash Attention不可用**

```
症状：ImportError: flash_attn not found
原因：CUDA/PyTorch版本不兼容
解决方案：
1. 检查CUDA版本：nvcc --version
2. 检查PyTorch版本：python -c "import torch; print(torch.__version__)"
3. 安装兼容版本：pip install flash-attn==2.3.6 --no-build-isolation
4. 如果仍然失败，使用--attn_implementation sdpa
```

**问题3：DeepSpeed初始化失败**

```
症状：RuntimeError: DeepSpeed initialization failed
原因：配置错误或环境问题
解决方案：
1. 检查accelerate配置文件
2. 确认deepspeed版本：pip show deepspeed
3. 尝试使用ZeRO-2而非ZeRO-3
4. 检查NCCL环境变量
```

**问题4：vLLM启动失败**

```
症状：vLLM engine initialization failed
原因：显存不足或配置错误
解决方案：
1. 减小vllm_gpu_memory_utilization
2. 减小max_model_len
3. 检查GPU是否被其他进程占用
4. 尝试不使用vLLM，使用transformers生成
```

**问题5：训练loss不下降**

```
症状：训练loss保持不变或震荡
原因：学习率太小/太大，或数据问题
解决方案：
1. 检查学习率（默认5e-6）
2. 检查数据格式是否正确
3. 检查梯度是否正常（gradient_clip）
4. 尝试不同的warmup策略
```

**问题6：评估结果异常**

```
症状：评估准确率为0或异常低
原因：模型加载问题或评估脚本问题
解决方案：
1. 检查模型是否正确加载
2. 检查chat template是否正确
3. 检查评估数据集格式
4. 手动测试几个样本
```

### 8.2 调试技巧

**技巧1：监控GPU使用**

```bash
# 实时监控GPU使用
watch -n 1 nvidia-smi

# 监控特定进程
nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total --format=csv -l 1
```

**技巧2：监控训练过程**

```bash
# 查看训练日志
tail -f output/opsd_3090/train.log

# 查看WandB日志
wandb sync output/opsd_3090/wandb/
```

**技巧3：快速验证配置**

```python
# 快速验证配置是否正确
python -c "
from opsd_train import *
from opsd_trainer import OPSDTrainer

# 加载配置
args = parse_args()
print(f'Config: {args}')

# 验证模型加载
model = load_model(args.model_name_or_path)
print(f'Model loaded: {model.dtype}')

# 验证数据加载
dataset = load_dataset(args.dataset)
print(f'Dataset loaded: {len(dataset)} samples')
"
```

---

## 九、资源优化建议

### 9.1 显存优化

```python
# 1. 使用gradient checkpointing
training_args.gradient_checkpointing = True

# 2. 使用混合精度
training_args.fp16 = True  # 或 bf16

# 3. 使用ZeRO-2
deepspeed_config = {
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {"device": "cpu"},
    }
}

# 4. 减小batch size
training_args.per_device_train_batch_size = 2
training_args.gradient_accumulation_steps = 4

# 5. 减小序列长度
training_args.max_length = 8192
```

### 9.2 计算优化

```python
# 1. 使用Flash Attention
model_kwargs["attn_implementation"] = "flash_attention_2"

# 2. 使用gradient accumulation
training_args.gradient_accumulation_steps = 4

# 3. 使用多GPU并行
training_args.num_processes = 8

# 4. 使用vLLM加速推理
training_args.use_vllm = True
training_args.vllm_gpu_memory_utilization = 0.4
```

### 9.3 时间优化

```python
# 1. 减少评估频率
training_args.save_steps = 25  # 而不是10

# 2. 减少采样数量
eval_config.val_n = 6  # 而不是12

# 3. 使用更少的checkpoint
checkpoints = [25, 50, 75, 100]  # 而不是每10步

# 4. 并行评估
# 使用多GPU并行评估不同checkpoint
```

---

## 十、复现报告模板

### 10.1 实验环境

```
- GPU: 8× NVIDIA RTX 3090 (24GB)
- CUDA: 11.8/12.1
- PyTorch: 2.8.0
- DeepSpeed: 0.18.2
- Flash Attention: 2.3.6
```

### 10.2 实验配置

```
- 模型: Qwen3-1.7B
- 训练方法: OPSD (On-Policy Self-Distillation)
- LoRA配置: r=64, alpha=128
- 学习率: 5e-6
- Batch size: 2×4×8 = 64
- 训练步数: 100
- 生成长度: 1024
```

### 10.3 结果对比

| 方法 | AIME24 | AIME25 | HMMT25 | 平均 |
|------|--------|--------|--------|------|
| Base | 51.5% | 36.7% | 23.1% | 37.1% |
| SFT | 48.4% | 36.3% | 22.7% | 35.8% |
| GRPO | 51.1% | 38.3% | 23.7% | 37.7% |
| **OPSD** | **57.2%** | **43.9%** | **29.2%** | **43.4%** |

**复现结果**（待填写）：

| 方法 | AIME24 | AIME25 | HMMT25 | 平均 |
|------|--------|--------|--------|------|
| Base | - | - | - | - |
| SFT | - | - | - | - |
| GRPO | - | - | - | - |
| **OPSD** | - | - | - | - |

### 10.4 关键发现

1. **显存限制**：3090的24GB显存限制了batch size，需要使用gradient accumulation补偿
2. **训练速度**：3090比H100慢约10-14倍，总训练时间约15-20小时
3. **性能差距**：由于配置调整，可能与论文结果有1-3%的差距
4. **稳定性**：KL Clipping对于训练稳定性至关重要

### 10.5 改进建议

1. **如果资源允许**：使用更大的模型（4B/8B）可能获得更好的结果
2. **如果时间允许**：尝试不同的超参数组合（learning rate, clip value）
3. **如果显存允许**：增大batch size可能提高训练稳定性
4. **进一步优化**：尝试课程学习或数据增强

---

## 附录：快速启动脚本

### A.1 一键复现脚本

**文件**：`reproduce_all.sh`

```bash
#!/bin/bash
# OPSD项目一键复现脚本 - 3090适配版本

set -e  # 遇到错误立即退出

echo "=========================================="
echo "OPSD项目复现 - 8卡3090版本"
echo "=========================================="

# Step 1: 环境检查
echo "Step 1: 检查环境..."
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import deepspeed; print(f'DeepSpeed: {deepspeed.__version__}')"
python -c "import peft; print(f'PEFT: {peft.__version__}')"

# Step 2: 数据准备
echo "Step 2: 准备数据..."
if [ ! -d "./data/openthoughts_math_30k" ]; then
    python -c "
from datasets import load_dataset
dataset = load_dataset('siyanzhao/Openthoughts_math_30k_opsd')
dataset.save_to_disk('./data/openthoughts_math_30k')
print('Dataset saved')
"
fi

# Step 3: 模型下载
echo "Step 3: 检查模型..."
if [ ! -d "./models/Qwen3-1.7B" ]; then
    echo "请先下载模型："
    echo "python -c \"from transformers import AutoModelForCausalLM, AutoTokenizer; "
    echo "model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-1.7B'); "
    echo "model.save_pretrained('./models/Qwen3-1.7B')\""
    exit 1
fi

# Step 4: 训练SFT基线
echo "Step 4: 训练SFT基线..."
bash scripts/run_sft_3090.sh

# Step 5: 训练GRPO基线
echo "Step 5: 训练GRPO基线..."
bash scripts/run_grpo_3090.sh

# Step 6: 训练OPSD
echo "Step 6: 训练OPSD..."
bash scripts/run_opsd_1b_3090.sh

# Step 7: 评估
echo "Step 7: 评估结果..."
bash eval/run_eval_all_3090.sh

# Step 8: 分析结果
echo "Step 8: 分析结果..."
python eval/analyze_results.py

echo "=========================================="
echo "复现完成！"
echo "=========================================="
```

### A.2 快速验证脚本

**文件**：`quick_verify.sh`

```bash
#!/bin/bash
# 快速验证脚本 - 检查环境是否正确配置

echo "=========================================="
echo "快速验证 - 检查环境配置"
echo "=========================================="

# 检查GPU
echo "1. 检查GPU..."
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

# 检查PyTorch
echo "2. 检查PyTorch..."
python -c "
import torch
print(f'PyTorch版本: {torch.__version__}')
print(f'CUDA可用: {torch.cuda.is_available()}')
print(f'GPU数量: {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
"

# 检查DeepSpeed
echo "3. 检查DeepSpeed..."
python -c "import deepspeed; print(f'DeepSpeed版本: {deepspeed.__version__}')"

# 检查Flash Attention
echo "4. 检查Flash Attention..."
python -c "
try:
    from flash_attn import flash_attn_func
    print('Flash Attention: 可用')
except ImportError:
    print('Flash Attention: 不可用（将使用SDPA）')
"

# 检查vLLM
echo "5. 检查vLLM..."
python -c "import vllm; print(f'vLLM版本: {vllm.__version__}')"

# 检查PEFT
echo "6. 检查PEFT..."
python -c "import peft; print(f'PEFT版本: {peft.__version__}')"

# 检查模型
echo "7. 检查模型..."
if [ -d "./models/Qwen3-1.7B" ]; then
    echo "模型已下载: ./models/Qwen3-1.7B"
else
    echo "模型未下载，请先下载模型"
fi

# 检查数据
echo "8. 检查数据..."
if [ -d "./data/openthoughts_math_30k" ]; then
    echo "数据已准备: ./data/openthoughts_math_30k"
else
    echo "数据未准备，请先下载数据"
fi

echo "=========================================="
echo "验证完成！"
echo "=========================================="
```

---

## 总结

这个复现计划针对8卡3090的资源限制，提供了完整的复现流程：

1. **环境配置**：详细的依赖安装和验证步骤
2. **数据准备**：数据集下载和预处理
3. **模型下载**：Qwen3-1.7B/4B模型准备
4. **训练复现**：SFT、GRPO、OPSD的完整训练流程
5. **评估复现**：评估脚本和结果分析
6. **故障排查**：常见问题和解决方案
7. **时间规划**：4天26小时的详细计划
8. **资源优化**：显存、计算、时间的优化策略

**关键调整**：
- Batch size减小（4→2）
- 序列长度减小（20000→8192）
- vLLM显存占用减小（0.6→0.4）
- 评估采样数量减小（12→6）
- 使用gradient accumulation补偿batch size

**预期结果**：
- 训练时间：15-20小时（比H100慢10-14倍）
- 显存使用：18-22GB/卡
- 性能差距：可能与论文有1-3%的差距

按照这个计划，你可以在4天内完整复现OPSD项目，并深入理解其核心思想和实现细节。
