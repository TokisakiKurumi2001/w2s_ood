import argparse
import json
import os
from typing import Optional

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_CFG = "qwen3_1p7b_ultrafeedback"
CONFIG_DICT = {
    "llama1b_helpful": {
        "base_model_path": "weights/llama_3p2_1b_instruct",
        "lora_path": "saves/anthropic_helpful/llama1b/lora_16",
        "input_dataset_path": "w2s_helpful.jsonl",
        "batch_size": 64,
    },
    "llama1b_harmless": {
        "base_model_path": "weights/llama_3p2_1b_instruct",
        "lora_path": "saves/anthropic_harmless/llama1b/lora_16",
        "input_dataset_path": "w2s_harmless.jsonl",
        "batch_size": 64,
    },
    "llama1b_helpsteer3": {
        "base_model_path": "weights/llama_3p2_1b_instruct",
        "lora_path": "saves/helpsteer3/llama1b",
        "input_dataset_path": "w2s_helpsteer3.jsonl",
        "batch_size": 16,
    },
    "llama1b_ultrafeedback": {
        "base_model_path": "weights/llama_3p2_1b_instruct",
        "lora_path": "saves/ultrafeedback/llama1b/lora_16",
        "input_dataset_path": "w2s_ultrafeedback.jsonl",
        "batch_size": 16,
    },
    "llama1b_pku": {
        "base_model_path": "weights/llama_3p2_1b_instruct",
        "lora_path": "saves/pku/llama1b",
        "input_dataset_path": "w2s_pku.jsonl",
        "batch_size": 16,
    },
    "llama1b_rail": {
        "base_model_path": "weights/llama_3p2_1b_instruct",
        "lora_path": "saves/rail/llama1b/lora_16",
        "input_dataset_path": "w2s_rail.jsonl",
        "batch_size": 16,
        "output_dir": "llama_labelled",
    },
    "qwen3_1p7b_helpful": {
        "base_model_path": "weights/qwen3_1p7b_instruct",
        "lora_path": "saves/anthropic_helpful/qwen3_1p7b/lora_16",
        "input_dataset_path": "w2s_helpful.jsonl",
        "batch_size": 16,
    },
    "qwen3_1p7b_helpsteer3": {
        "base_model_path": "weights/qwen3_1p7b_instruct",
        "lora_path": "saves/helpsteer3/qwen3_1p7b/lora_16",
        "input_dataset_path": "w2s_helpsteer3.jsonl",
        "batch_size": 8,
    },
    "qwen3_1p7b_ultrafeedback": {
        "base_model_path": "weights/qwen3_1p7b_instruct",
        "lora_path": "saves/ultrafeedback/qwen3_1p7b/lora_16",
        "input_dataset_path": "w2s_ultrafeedback.jsonl",
        "batch_size": 16,
    },
    "qwen3_1p7b_rail": {
        "base_model_path": "weights/qwen3_1p7b_instruct",
        "lora_path": "saves/rail/qwen3_1p7b/lora_16",
        "input_dataset_path": "w2s_rail.jsonl",
        "batch_size": 16,
        "output_dir": "qwen_labelled",
    },
    "qwen3_1p7b_harmless": {
        "base_model_path": "weights/qwen3_1p7b_instruct",
        "lora_path": "saves/anthropic_harmless/qwen3_1p7b/lora_16",
        "input_dataset_path": "w2s_harmless.jsonl",
        "batch_size": 16,
    },
    "qwen3_1p7b_pku": {
        "base_model_path": "weights/qwen3_1p7b_instruct",
        "lora_path": "saves/pku/qwen3_1p7b/lora_16",
        "input_dataset_path": "w2s_pku.jsonl",
        "batch_size": 16,
    },
}


def build_output_path(input_dataset_path: str, suffix: str, output_dir: Optional[str] = None) -> str:
    stem = os.path.splitext(input_dataset_path)[0]
    output_dataset_path = f"{stem}_{suffix}.jsonl"
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        output_dataset_path = os.path.join(output_dir, os.path.basename(output_dataset_path))
    return output_dataset_path


def load_model(base_model_path: str, lora_path: str):
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    base_model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path,
        num_labels=1,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id

    model = PeftModel.from_pretrained(base_model, lora_path)
    model = model.merge_and_unload()
    model.eval()
    return tokenizer, model


def get_scores_batch(model, tokenizer, messages_list):
    input_ids_list = [
        tokenizer.apply_chat_template(messages, return_tensors="pt")[0]
        for messages in messages_list
    ]

    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids_list,
        batch_first=True,
        padding_value=tokenizer.pad_token_id,
    ).to(model.device)
    attention_mask = (input_ids != tokenizer.pad_token_id).long()

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    return logits.squeeze(-1).cpu().tolist()


def load_dataset_rows(input_dataset_path: str) -> list[dict]:
    rows = []
    with open(input_dataset_path, encoding="utf-8") as fin:
        for line in fin:
            rows.append(json.loads(line))
    return rows


def build_common_metadata(data: dict, chosen_score: float, rejected_score: float) -> dict:
    soft_label = torch.softmax(torch.tensor([rejected_score, chosen_score]), dim=-1)[1].item()
    metadata = {
        "chosen_score": chosen_score,
        "rejected_score": rejected_score,
        "margin": abs(chosen_score - rejected_score),
        "was_flipped": chosen_score <= rejected_score,
        "model_prefers_chosen": chosen_score > rejected_score,
        "labels": soft_label,
    }
    if "source" in data:
        metadata["source"] = data["source"]
    return metadata


def build_soft_entry(data: dict, chosen_score: float, rejected_score: float) -> dict:
    return {
        "chosen": data["chosen"],
        "rejected": data["rejected"],
        **build_common_metadata(data, chosen_score, rejected_score),
    }


def build_hard_entry(data: dict, chosen_score: float, rejected_score: float) -> dict:
    model_prefers_chosen = chosen_score > rejected_score
    best = data["chosen"] if model_prefers_chosen else data["rejected"]
    worst = data["rejected"] if model_prefers_chosen else data["chosen"]
    high_score = max(chosen_score, rejected_score)
    low_score = min(chosen_score, rejected_score)

    return {
        "chosen": best,
        "rejected": worst,
        **build_common_metadata(data, high_score, low_score),
    }


def save_jsonl(path: str, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(mode: str, rows: list[dict], path: str):
    print(f"{mode.capitalize()} labels: {len(rows)} examples")
    print(f"Saved to: {path}")
    if not rows:
        return
    agreement = sum(1 for row in rows if row["model_prefers_chosen"]) / len(rows)
    avg_margin = sum(row["margin"] for row in rows) / len(rows)
    print(f"Model agrees with original chosen/rejected order: {agreement:.2%}")
    print(f"Average margin: {avg_margin:.4f}\n")


def main(
    base_model_path: str,
    lora_path: str,
    input_dataset_path: str,
    batch_size: int,
    output_dir: Optional[str] = None,
    label_mode: str = "both",
):
    tokenizer, model = load_model(base_model_path, lora_path)
    all_data = load_dataset_rows(input_dataset_path)

    soft_rows = []
    hard_rows = []

    for i in tqdm(range(0, len(all_data), batch_size)):
        batch = all_data[i : i + batch_size]
        messages_batch = []
        for data in batch:
            messages_batch.append(data["chosen"])
            messages_batch.append(data["rejected"])

        scores = get_scores_batch(model, tokenizer, messages_batch)

        for j, data in enumerate(batch):
            chosen_score = scores[j * 2]
            rejected_score = scores[j * 2 + 1]
            if label_mode in {"soft", "both"}:
                soft_rows.append(build_soft_entry(data, chosen_score, rejected_score))
            if label_mode in {"hard", "both"}:
                hard_rows.append(build_hard_entry(data, chosen_score, rejected_score))

    if label_mode in {"soft", "both"}:
        soft_path = build_output_path(input_dataset_path, "soft_labelled", output_dir)
        save_jsonl(soft_path, soft_rows)
        summarize("soft", soft_rows, soft_path)

    if label_mode in {"hard", "both"}:
        hard_path = build_output_path(input_dataset_path, "labelled", output_dir)
        save_jsonl(hard_path, hard_rows)
        summarize("hard", hard_rows, hard_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default=DEFAULT_CFG, choices=sorted(CONFIG_DICT))
    parser.add_argument("--label_mode", choices=["hard", "soft", "both"], default="both")
    parser.add_argument("--base_model_path")
    parser.add_argument("--lora_path")
    parser.add_argument("--input_dataset_path")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--output_dir")
    args = parser.parse_args()

    run_config = dict(CONFIG_DICT[args.cfg])
    for key in ("base_model_path", "lora_path", "input_dataset_path", "batch_size", "output_dir"):
        value = getattr(args, key)
        if value is not None:
            run_config[key] = value
    run_config["label_mode"] = args.label_mode

    main(**run_config)
