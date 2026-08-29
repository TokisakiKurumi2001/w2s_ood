import torch
from trl import RewardTrainer


class ConfTrainer(RewardTrainer):
    def __init__(self, aux_coef: float = 0.5, warmup_frac: float = 0.1, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.aux_coef = aux_coef
        self.warmup_frac = warmup_frac
        self._signature_columns = ["chosen_input_ids", "rejected_input_ids", "margin", "labels"]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        mode = "train" if self.model.training else "eval"
        if self.state.max_steps > 0:
            step_frac = self.state.global_step / self.state.max_steps
        else:
            total_steps = len(self.get_train_dataloader()) * self.args.num_train_epochs
            step_frac = self.state.global_step / max(total_steps, 1)

        inputs["use_cache"] = False
        labels = inputs.pop("labels").float()
        outputs = model(**inputs)

        rewards_chosen, rewards_rejected = torch.chunk(outputs.logits.squeeze(-1), chunks=2)
        preds = torch.softmax(torch.stack([rewards_rejected, rewards_chosen], dim=-1), dim=-1)
        weak_labels = torch.stack([1 - labels, labels], dim=-1)

        coef = 1.0 if step_frac > self.warmup_frac else step_frac / self.warmup_frac
        coef *= self.aux_coef

        mean_weak = torch.mean(weak_labels, dim=0)
        threshold = torch.quantile(preds[:, 0], mean_weak[1])

        strong_preds = torch.stack(
            [
                (preds[:, 0] >= threshold).float(),
                (preds[:, 0] < threshold).float(),
            ],
            dim=1,
        )
        target = weak_labels * (1 - coef) + strong_preds.detach() * coef
        logits_2class = torch.stack([rewards_rejected, rewards_chosen], dim=-1)

        loss = torch.nn.functional.cross_entropy(logits_2class, target, reduction="none").mean()

        if mode == "train":
            num_tokens_in_batch = self.accelerator.gather_for_metrics(inputs["attention_mask"].sum()).sum().item()
            self._total_train_tokens += num_tokens_in_batch
        self._metrics[mode]["num_tokens"] = [self._total_train_tokens]

        with torch.no_grad():
            all_rewards = self.accelerator.gather(outputs.logits)
            self._metrics[mode]["min_reward"].append(all_rewards.min().item())
            self._metrics[mode]["mean_reward"].append(all_rewards.mean().item())
            self._metrics[mode]["max_reward"].append(all_rewards.max().item())

            mean_accuracy = (rewards_chosen > rewards_rejected).float().mean()
            mean_accuracy = self.accelerator.gather_for_metrics(mean_accuracy).mean().item()
            self._metrics[mode]["accuracy"].append(mean_accuracy)

            mean_margin = (rewards_chosen - rewards_rejected).mean()
            mean_margin = self.accelerator.gather_for_metrics(mean_margin).mean()
            self._metrics[mode]["margin"].append(mean_margin.item())

        return (loss, outputs) if return_outputs else loss
