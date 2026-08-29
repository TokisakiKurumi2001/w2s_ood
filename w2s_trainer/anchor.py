from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F
from trl import RewardTrainer


class AnchoredPreferenceTrainer(RewardTrainer):
    """Soft-label reward trainer with representation anchoring.

    For PEFT models, the frozen reference is the current model with adapters
    disabled. For full fine-tuning, pass a separate frozen reference_model.
    """

    def __init__(
        self,
        anchor_lambda: float = 1e-2,
        reference_model: torch.nn.Module | None = None,
        *args,
        **kwargs,
    ):
        if anchor_lambda < 0:
            raise ValueError("anchor_lambda must be non-negative.")

        super().__init__(*args, **kwargs)
        self.anchor_lambda = anchor_lambda
        self.reference_model = reference_model
        self._signature_columns = ["chosen_input_ids", "rejected_input_ids", "margin", "labels"]

        if self.reference_model is not None:
            self.reference_model.eval()
            for param in self.reference_model.parameters():
                param.requires_grad_(False)

    def _unwrap_model(self, model):
        if hasattr(self, "accelerator") and self.accelerator is not None:
            return self.accelerator.unwrap_model(model)
        return getattr(model, "module", model)

    def _find_backbone(self, model):
        model = self._unwrap_model(model)
        if hasattr(model, "get_base_model"):
            model = model.get_base_model()

        base_model_prefix = getattr(model, "base_model_prefix", None)
        if base_model_prefix and hasattr(model, base_model_prefix):
            backbone = getattr(model, base_model_prefix)
            if isinstance(backbone, torch.nn.Module):
                return backbone

        for attr in ("model", "transformer", "encoder"):
            backbone = getattr(model, attr, None)
            if isinstance(backbone, torch.nn.Module):
                return backbone

        raise ValueError(
            "Could not find the transformer backbone to capture hidden states. "
            "Pass a model with a standard `model`/`transformer` backbone."
        )

    @staticmethod
    def _extract_hidden_state(output):
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state
        if isinstance(output, dict) and "last_hidden_state" in output:
            return output["last_hidden_state"]
        if isinstance(output, (tuple, list)) and output:
            return output[0]
        raise ValueError("Backbone output does not expose a last hidden state.")

    @contextmanager
    def _preserve_training_mode(self, model):
        was_training = model.training
        try:
            yield
        finally:
            model.train(was_training)

    @contextmanager
    def _disable_adapters(self, model):
        unwrapped = self._unwrap_model(model)
        if hasattr(unwrapped, "disable_adapter"):
            with unwrapped.disable_adapter():
                yield
        else:
            yield

    def _forward_with_last_hidden(
        self,
        model,
        inputs: dict[str, torch.Tensor],
        *,
        no_grad: bool = False,
        disable_adapters: bool = False,
        eval_mode: bool = False,
    ):
        captured: dict[str, torch.Tensor] = {}
        backbone = self._find_backbone(model)

        def capture_hook(_module, _args, output):
            captured["last_hidden"] = self._extract_hidden_state(output)

        hook_handle = backbone.register_forward_hook(capture_hook)
        grad_context = torch.no_grad() if no_grad else nullcontext()
        adapter_context = self._disable_adapters(model) if disable_adapters else nullcontext()
        mode_context = self._preserve_training_mode(model) if eval_mode else nullcontext()

        try:
            with mode_context:
                if eval_mode:
                    model.eval()
                with adapter_context, grad_context:
                    outputs = model(**inputs)
        finally:
            hook_handle.remove()

        if "last_hidden" not in captured:
            raise RuntimeError("Failed to capture the model's last hidden state.")
        return outputs, captured["last_hidden"]

    def _reference_forward(self, model, inputs):
        if self.reference_model is not None:
            device = inputs["input_ids"].device
            try:
                reference_device = next(self.reference_model.parameters()).device
            except StopIteration:
                reference_device = device
            if reference_device != device:
                self.reference_model.to(device)
            return self._forward_with_last_hidden(
                self.reference_model,
                inputs,
                no_grad=True,
                eval_mode=True,
            )[1]

        unwrapped = self._unwrap_model(model)
        if not hasattr(unwrapped, "disable_adapter"):
            raise ValueError(
                "AnchoredPreferenceTrainer needs either a PEFT model with "
                "`disable_adapter()` or an explicit frozen reference_model."
            )
        return self._forward_with_last_hidden(
            model,
            inputs,
            no_grad=True,
            disable_adapters=True,
            eval_mode=True,
        )[1]

    @staticmethod
    def _masked_mse(
        current_hidden: torch.Tensor,
        reference_hidden: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        reference_hidden = reference_hidden.to(device=current_hidden.device, dtype=current_hidden.dtype)
        mask = attention_mask.to(device=current_hidden.device, dtype=torch.bool).unsqueeze(-1)
        squared_error = (current_hidden.float() - reference_hidden.float()).pow(2)
        masked_error = squared_error * mask.to(dtype=squared_error.dtype)
        denom = mask.sum().clamp_min(1).to(dtype=squared_error.dtype) * current_hidden.size(-1)
        return masked_error.sum() / denom

    @staticmethod
    def _masked_mse_per_sample(
        current_hidden: torch.Tensor,
        reference_hidden: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        reference_hidden = reference_hidden.to(device=current_hidden.device, dtype=current_hidden.dtype)
        mask = attention_mask.to(device=current_hidden.device, dtype=torch.bool).unsqueeze(-1)
        squared_error = (current_hidden.float() - reference_hidden.float()).pow(2)
        masked_error = squared_error * mask.to(dtype=squared_error.dtype)
        token_counts = mask.sum(dim=1).squeeze(-1).clamp_min(1).to(dtype=squared_error.dtype)
        return masked_error.sum(dim=(1, 2)) / (token_counts * current_hidden.size(-1))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        mode = "train" if self.model.training else "eval"

        model_inputs = dict(inputs)
        labels = model_inputs.pop("labels").float()
        model_inputs["use_cache"] = False

        outputs, current_hidden = self._forward_with_last_hidden(model, model_inputs)
        with torch.no_grad():
            reference_hidden = self._reference_forward(model, model_inputs)

        rewards_chosen, rewards_rejected = torch.chunk(outputs.logits.squeeze(-1), chunks=2)
        preference_logits = rewards_chosen - rewards_rejected

        bt_loss = F.binary_cross_entropy_with_logits(preference_logits, labels)
        anchor_loss = self._masked_mse(
            current_hidden=current_hidden,
            reference_hidden=reference_hidden,
            attention_mask=model_inputs["attention_mask"],
        )
        loss = bt_loss + self.anchor_lambda * anchor_loss

        if mode == "train":
            num_tokens_in_batch = self.accelerator.gather_for_metrics(
                model_inputs["attention_mask"].sum()
            ).sum().item()
            self._total_train_tokens += num_tokens_in_batch
        self._metrics[mode]["num_tokens"] = [self._total_train_tokens]

        with torch.no_grad():
            all_rewards = self.accelerator.gather(outputs.logits)
            self._metrics[mode]["min_reward"].append(all_rewards.min().item())
            self._metrics[mode]["mean_reward"].append(all_rewards.mean().item())
            self._metrics[mode]["max_reward"].append(all_rewards.max().item())

            mean_accuracy = ((preference_logits > 0) == (labels > 0.5)).float().mean()
            mean_accuracy = self.accelerator.gather_for_metrics(mean_accuracy).mean().item()
            self._metrics[mode]["accuracy"].append(mean_accuracy)

            mean_margin = (rewards_chosen - rewards_rejected).mean()
            mean_margin = self.accelerator.gather_for_metrics(mean_margin).mean()
            self._metrics[mode]["margin"].append(mean_margin.item())

            mean_bt_loss = self.accelerator.gather_for_metrics(bt_loss.detach()).mean().item()
            self._metrics[mode]["bt_loss"] = self._metrics[mode].get("bt_loss", [])
            self._metrics[mode]["bt_loss"].append(mean_bt_loss)

            mean_anchor_loss = self.accelerator.gather_for_metrics(anchor_loss.detach()).mean().item()
            self._metrics[mode]["anchor_loss"] = self._metrics[mode].get("anchor_loss", [])
            self._metrics[mode]["anchor_loss"].append(mean_anchor_loss)

            teacher_l1 = (torch.sigmoid(preference_logits) - labels).abs().mean()
            teacher_l1 = self.accelerator.gather_for_metrics(teacher_l1).mean().item()
            self._metrics[mode]["teacher_l1"] = self._metrics[mode].get("teacher_l1", [])
            self._metrics[mode]["teacher_l1"].append(teacher_l1)

            self._metrics[mode]["anchor_lambda"] = [self.anchor_lambda]

        return (loss, outputs) if return_outputs else loss
