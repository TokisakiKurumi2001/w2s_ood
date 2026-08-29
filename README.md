# Weak-to-strong under zero-shot preference-domain shift

## Environment setup

```shell
uv sync
```

## Label data

Each dataset row should contain:

```json
{"chosen": [...], "rejected": [...]}
```

For `conf` and `anchor`, the JSONL should also contain:

```json
{"chosen": [...], "rejected": [...], "labels": 0.73}
```

Generate both hard and soft labels:

```bash
python soft_label.py --cfg qwen3_1p7b_ultrafeedback --label_mode both
```

Generate only soft labels:

```bash
python soft_label.py --cfg llama1b_helpful --label_mode soft
```

Override a preset manually:

```bash
python soft_label.py \
  --cfg llama1b_helpful \
  --label_mode hard \
  --input_dataset_path w2s_helpful.jsonl \
  --lora_path saves/anthropic_helpful/llama1b/lora_16
```

Outputs:

- hard labels: `*_labelled.jsonl`
- soft labels: `*_soft_labelled.jsonl`

## Train

Run from a YAML config:

```bash
python shinkanshen.py --config configs/helpful/llama1b_llama8b_conf.yaml
```

Or call the trainer directly:

```bash
python main_train.py \
  --model_name_or_path weights/llama_3p1_8b_instruct \
  --dataset_name w2s_helpful_soft_labelled.jsonl \
  --training_mode conf \
  --output_dir saves/helpful_conf \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --num_train_epochs 3 \
  --learning_rate 2e-4 \
  --max_length 2048 \
  --bf16 true \
  --use_peft \
  --lora_task_type SEQ_CLS \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_target_modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --report_to none
```

Training modes:

- `normal`: train on an HF preference dataset
- `w2s`: train on a hard-labeled JSONL dataset
- `conf`: train on a soft-labeled JSONL dataset
- `anchor`: train on a soft-labeled JSONL dataset with representation anchoring

## Evaluate

```bash
python eval_scalar.py \
  --base_model_path weights/llama_3p1_8b_instruct \
  --lora_path saves/anthropic_helpful/llama1b_llama8b_conf \
  --model_cfg_name helpful_conf \
  --eval_cfg all_helpful
```
