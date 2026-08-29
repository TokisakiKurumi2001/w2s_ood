import json
import os
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from accelerate import logging
from datasets import Dataset, load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, HfArgumentParser

from peft import get_peft_model
from trl import (
    ModelConfig,
    RewardConfig,
    ScriptArguments,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.trainer.reward_trainer import DataCollatorForPreference

from w2s_trainer.anchor import AnchoredPreferenceTrainer
from w2s_trainer.conf import ConfTrainer
from w2s_trainer.naive import NaiveTrainer


logger = logging.get_logger(__name__)


@dataclass
class AdditionalArguments:
    training_mode: Literal["normal", "w2s", "conf", "anchor"] = field(
        default="normal",
        metadata={"help": "Training mode"},
    )
    dataset_name_type: str = field(
        default="helpful",
        metadata={"help": "Dataset name type used for validation-file naming"},
    )
    data_split: str = field(
        default="train",
        metadata={"help": "Dataset split for HF datasets"},
    )
    anchor_lambda: float = field(
        default=1e-4,
        metadata={"help": "Coefficient for representation anchoring loss"},
    )


class DataCollatorForSoftPreference(DataCollatorForPreference):
    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        output = super().torch_call(examples)
        output["labels"] = torch.tensor([example["labels"] for example in examples], dtype=torch.float)
        return output


class SoftProcessedData:
    def __init__(self, tokenizer: AutoTokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def preprocess_function(self, examples):
        chosen_texts = [
            self.tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
            for conv in examples["chosen"]
        ]
        rejected_texts = [
            self.tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
            for conv in examples["rejected"]
        ]
        chosen_encodings = self.tokenizer(chosen_texts, truncation=False)
        rejected_encodings = self.tokenizer(rejected_texts, truncation=False)
        return {
            "chosen_input_ids": chosen_encodings["input_ids"],
            "rejected_input_ids": rejected_encodings["input_ids"],
            "labels": examples["labels"],
        }

    def filter_function(self, example):
        return (
            len(example["chosen_input_ids"]) <= self.max_length
            and len(example["rejected_input_ids"]) <= self.max_length
        )


def load_pairwise_jsonl(path: str, include_labels: bool) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fin:
        for line in fin:
            row = json.loads(line)
            item = {"chosen": row["chosen"], "rejected": row["rejected"]}
            if include_labels:
                item["labels"] = row["labels"]
            data.append(item)
    return data


if __name__ == "__main__":
    parser = HfArgumentParser((AdditionalArguments, ScriptArguments, RewardConfig, ModelConfig))
    added_args, script_args, training_args, model_args = parser.parse_args_into_dataclasses()

    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    model_kwargs = {
        "revision": model_args.model_revision,
        "use_cache": False if training_args.gradient_checkpointing else True,
        "dtype": dtype,
    }
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    model = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path,
        num_labels=1,
        trust_remote_code=model_args.trust_remote_code,
        **model_kwargs,
    )
    tokenizer = None

    if model_args.use_peft and model_args.lora_task_type != "SEQ_CLS":
        logger.warning(
            "Using PEFT with a task type other than `SEQ_CLS` can silently break reward training."
        )

    split_seed = training_args.seed
    if added_args.training_mode == "normal":
        dataset = load_dataset(
            script_args.dataset_name,
            name=script_args.dataset_config,
            split=added_args.data_split,
        )
        keep_columns = ["chosen", "rejected"]
        remove_columns = [column for column in dataset.column_names if column not in keep_columns]
        dataset = dataset.remove_columns(remove_columns)
        dataset = dataset.train_test_split(test_size=0.5, seed=split_seed)
        w2s_ds = dataset.pop("test")
        w2s_path = f"w2s_{added_args.dataset_name_type}.jsonl"
        if not os.path.exists(w2s_path):
            with open(w2s_path, "w", encoding="utf-8") as fout:
                for example in w2s_ds:
                    fout.write(json.dumps(example, ensure_ascii=False) + "\n")
        dataset = dataset["train"].train_test_split(test_size=0.2, seed=split_seed)
    elif added_args.training_mode == "w2s":
        dataset = Dataset.from_list(load_pairwise_jsonl(script_args.dataset_name, include_labels=False))
        dataset = dataset.train_test_split(test_size=0.2, seed=split_seed)
    elif added_args.training_mode in {"conf", "anchor"}:
        tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
        tokenizer.padding_side = "right"
        tokenizer.pad_token_id = tokenizer.eos_token_id

        dataset = Dataset.from_list(load_pairwise_jsonl(script_args.dataset_name, include_labels=True))
        dataset = dataset.train_test_split(test_size=0.2, seed=split_seed)

        soft_data_processor = SoftProcessedData(tokenizer, training_args.max_length)
        dataset = dataset.map(
            soft_data_processor.preprocess_function,
            batched=True,
            remove_columns=dataset["train"].column_names,
        )
        dataset["train"] = dataset["train"].filter(soft_data_processor.filter_function)
        dataset["test"] = dataset["test"].filter(soft_data_processor.filter_function)
    else:
        raise ValueError(f"Unsupported training mode after cleanup: {added_args.training_mode}")

    valid_path = f"{added_args.dataset_name_type}_valid.jsonl"
    if not os.path.exists(valid_path):
        with open(valid_path, "w", encoding="utf-8") as fout:
            for example in dataset["test"]:
                fout.write(json.dumps(example, ensure_ascii=False) + "\n")

    if added_args.training_mode == "conf":
        data_collator = DataCollatorForSoftPreference(
            pad_token_id=tokenizer.pad_token_id,
            pad_to_multiple_of=training_args.pad_to_multiple_of,
        )
        trainer = ConfTrainer(
            data_collator=data_collator,
            model=model,
            args=training_args,
            train_dataset=dataset[script_args.dataset_train_split],
            eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
            peft_config=get_peft_config(model_args),
        )
    elif added_args.training_mode == "anchor":
        data_collator = DataCollatorForSoftPreference(
            pad_token_id=tokenizer.pad_token_id,
            pad_to_multiple_of=training_args.pad_to_multiple_of,
        )
        model.config.pad_token_id = tokenizer.pad_token_id

        reference_model = None
        if not model_args.use_peft:
            reference_model = AutoModelForSequenceClassification.from_pretrained(
                model_args.model_name_or_path,
                num_labels=1,
                trust_remote_code=model_args.trust_remote_code,
                **model_kwargs,
            )
            reference_model.config.pad_token_id = tokenizer.pad_token_id

        trainer = AnchoredPreferenceTrainer(
            data_collator=data_collator,
            model=model,
            args=training_args,
            train_dataset=dataset[script_args.dataset_train_split],
            eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
            peft_config=get_peft_config(model_args),
            anchor_lambda=added_args.anchor_lambda,
            reference_model=reference_model,
        )
    else:
        trainer_cls = NaiveTrainer if added_args.training_mode in {"normal", "w2s"} else None
        trainer_model = model
        if added_args.training_mode == "normal" and model_args.use_peft:
            trainer_model = get_peft_model(model, get_peft_config(model_args))
        trainer = trainer_cls(
            model=trainer_model,
            args=training_args,
            train_dataset=dataset[script_args.dataset_train_split],
            eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
            peft_config=None if added_args.training_mode == "normal" and model_args.use_peft else get_peft_config(model_args),
        )

    trainer.train()
    trainer.save_model(training_args.output_dir)

    if training_args.eval_strategy != "no":
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)
