import argparse
import json
import os

import torch
from datasets import Dataset, load_dataset
from loguru import logger
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


EVAL_DS = {
    "helpful_anthropic": "raw_training_data/anthropic_helpful_test",
    "helpful_helpsteer3": "raw_training_data/helpsteer3_v2",
    "helpful_ultrafeedback": "raw_training_data/ultrafeedback",
    "harmless_anthropic": "raw_training_data/anthropic_harmless_test",
    "harmless_pku": "raw_training_data/pku_saferlhf_test",
    "harmless_rail": "raw_training_data/rail",
}


def load_scalar_model(base_model_path: str, lora_path: str):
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

    try:
        model = PeftModel.from_pretrained(base_model, lora_path)
        model = model.merge_and_unload()
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(
            lora_path,
            num_labels=1,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    model.eval()
    return tokenizer, model


def load_eval_dataset(dataset_path: str):
    if os.path.isfile(dataset_path):
        records = []
        with open(dataset_path, encoding="utf-8") as fin:
            for line in fin:
                records.append(json.loads(line))
        return Dataset.from_list(records)

    if dataset_path == "raw_training_data/hfh4_cai_harmless":
        return load_dataset(dataset_path, split="test_prefs")
    return load_dataset(dataset_path, split="test")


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


def evaluate_dataset(dataset_path, model, tokenizer, batch_size):
    dataset = load_eval_dataset(dataset_path)
    correct = 0
    total = 0

    for i in tqdm(range(0, len(dataset), batch_size)):
        batch = dataset[i : i + batch_size]
        messages_batch = []
        for chosen, rejected in zip(batch["chosen"], batch["rejected"]):
            messages_batch.append(chosen)
            messages_batch.append(rejected)

        scores = get_scores_batch(model, tokenizer, messages_batch)
        for j in range(len(batch["chosen"])):
            chosen_score = scores[j * 2]
            rejected_score = scores[j * 2 + 1]
            if chosen_score > rejected_score:
                correct += 1
            total += 1

    return correct / max(total, 1)


def main(base_model_path: str, lora_path: str, model_cfg_name: str, eval_cfg: str, batch_size: int, result_dir: str):
    tokenizer, model = load_scalar_model(base_model_path, lora_path)
    os.makedirs(result_dir, exist_ok=True)

    if eval_cfg == "all_helpful":
        eval_names = [name for name in EVAL_DS if name.startswith("helpful_")]
    elif eval_cfg == "all_harmless":
        eval_names = [name for name in EVAL_DS if name.startswith("harmless_")]
    elif ";" in eval_cfg:
        eval_names = eval_cfg.split(";")
    else:
        eval_names = [eval_cfg]

    for eval_name in eval_names:
        accuracy = evaluate_dataset(EVAL_DS[eval_name], model, tokenizer, batch_size)
        result_path = os.path.join(result_dir, f"{model_cfg_name}_{eval_name}.txt")
        with open(result_path, "w", encoding="utf-8") as fout:
            fout.write(f"Final Accuracy: {accuracy:.2%}\n")

        logger.success(f"{eval_name}: {accuracy:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", required=True)
    parser.add_argument("--lora_path", required=True)
    parser.add_argument("--model_cfg_name", required=True)
    parser.add_argument("--eval_cfg", default="all_helpful")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--result_dir", default="results")
    args = parser.parse_args()
    main(**vars(args))
