from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist

from ecos import METHODS
from ecos.distil_trainer import DistilTrainer
from ecos.entropy_flux import CALIBRATIONS, FLUX_VARIANTS, calibrate_target

_FLUX_SUM_KEYS = (
    "trajectory_count",
    "nonempty_count",
    "eligible_count",
    "unsafe_count",
    "solver_failed_count",
    "teacher_flux_sum",
    "ext_flux_sum",
    "bound_sum",
    "calibrated_flux_sum",
    "violation_sum",
    "correction_kl_sum",
    "dual_sum",
    "entropy_sum",
    "position_count",
    "baseline_fallback_count",
)


def _row_chunk_size(vocab_size: int, target_elements: int = 4_000_000) -> int:
    return max(1, min(256, target_elements // max(int(vocab_size), 1)))


def forward_kl(target_logps: torch.Tensor, student_logps: torch.Tensor, *, fp32: bool) -> torch.Tensor:
    shape = target_logps.shape[:-1]
    vocab_size = target_logps.shape[-1]
    target_flat = target_logps.reshape(-1, vocab_size)
    student_flat = student_logps.reshape(-1, vocab_size)
    chunk = _row_chunk_size(vocab_size)
    pieces = []
    for start in range(0, target_flat.shape[0], chunk):
        t = target_flat[start : start + chunk]
        s = student_flat[start : start + chunk]
        if fp32:
            t = torch.log_softmax(t.float(), dim=-1)
            s = s.float()
        pieces.append((t.exp() * (t - s)).sum(-1))
    return torch.cat(pieces, dim=0).view(shape)


def extrapolated_target(teacher_logps: torch.Tensor, student_logps: torch.Tensor, omega: float) -> torch.Tensor:
    logits = teacher_logps - student_logps.detach()
    logits.mul_(omega).add_(teacher_logps)
    logits = logits.clamp(min=-100.0)
    return logits - logits.logsumexp(dim=-1, keepdim=True)


def _copy_rows(dst: torch.Tensor, src: torch.Tensor, row_mask: torch.Tensor) -> torch.Tensor:
    flat_idx = row_mask.reshape(-1).nonzero(as_tuple=False).flatten()
    if flat_idx.numel() == 0:
        return dst
    vocab_size = dst.shape[-1]
    dst_flat = dst.reshape(-1, vocab_size)
    src_flat = src.reshape(-1, vocab_size)
    chunk = _row_chunk_size(vocab_size)
    for start in range(0, flat_idx.numel(), chunk):
        idx = flat_idx[start : start + chunk]
        dst_flat.index_copy_(0, idx, src_flat.index_select(0, idx))
    return dst


class ECOSTrainer(DistilTrainer):
    def __init__(
        self,
        *args,
        method: str = "ecos",
        omega: float = 0.1,
        flux_variant: str = "full",
        calibration: str = "tilt",
        **kwargs,
    ):
        method = str(method).lower()
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        flux_variant = str(flux_variant).lower()
        if flux_variant not in FLUX_VARIANTS:
            raise ValueError(f"flux_variant must be one of {FLUX_VARIANTS}, got {flux_variant!r}")
        calibration = str(calibration).lower()
        if calibration not in CALIBRATIONS:
            raise ValueError(f"calibration must be one of {CALIBRATIONS}, got {calibration!r}")
        if method != "ecos" and (flux_variant != "full" or calibration != "tilt"):
            raise ValueError("flux_variant and calibration can only be changed for method='ecos'")
        if calibration != "tilt" and flux_variant != "full":
            raise ValueError("non-tilt calibration requires flux_variant='full'")
        omega = float(omega)
        if not math.isfinite(omega) or omega < 0.0:
            raise ValueError(f"omega must be finite and non-negative, got {omega!r}")

        self.method = method
        self.omega = omega
        self.flux_variant = flux_variant
        self.calibration = calibration
        self.fp32_logps = method in ("exopsd", "ecos")
        super().__init__(*args, **kwargs)
        if method == "ecos":
            self._check_ecos_update()

    def _check_ecos_update(self) -> None:
        args = self.args
        issues = []
        if float(args.alpha) != 0.0:
            issues.append("alpha must be 0 (forward KL)")
        if not math.isclose(float(args.top_p), 1.0):
            issues.append("top_p must be 1.0")
        if args.top_k not in (None, 0, -1):
            issues.append("top_k must be disabled")
        if args.min_p not in (None, 0, 0.0):
            issues.append("min_p must be disabled")
        if not math.isclose(float(args.repetition_penalty), 1.0):
            issues.append("repetition_penalty must be 1.0")
        if not (float(args.temperature) > 0.0):
            issues.append("temperature must be > 0")
        if args.vllm_importance_sampling_correction:
            issues.append("vllm_importance_sampling_correction must be False")
        if args.mask_truncated_completions:
            issues.append("mask_truncated_completions must be False")
        if args.generate_from_teacher:
            issues.append("generate_from_teacher must be False")
        if issues:
            raise ValueError("ECOS requires an unmodified on-policy forward-KL update:\n  - " + "\n  - ".join(issues))

    def _compute_loss(self, model, inputs):
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        teacher_prompt_ids, teacher_prompt_mask = inputs["teacher_prompt_ids"], inputs["teacher_prompt_mask"]
        batch_size, length = completion_ids.shape
        device = completion_ids.device

        loss_mask = completion_mask
        if self.num_loss_tokens_to_skip > 0:
            positions = torch.arange(length, device=device).unsqueeze(0).expand(batch_size, -1)
            loss_mask = completion_mask * (positions >= self.num_loss_tokens_to_skip).to(loss_mask.dtype)

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        student_token_logps, student_logps, _ = self._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, length, compute_entropy=False
        )

        teacher_input_ids = torch.cat([teacher_prompt_ids, completion_ids], dim=1)
        teacher_attention_mask = torch.cat([teacher_prompt_mask, completion_mask], dim=1)
        with torch.no_grad():
            teacher_token_logps, teacher_logps, teacher_entropies = self._get_per_token_logps_and_entropies(
                self.ref_model, teacher_input_ids, teacher_attention_mask, length, compute_entropy=True
            )

        flux_stats = None
        target_logps = teacher_logps
        if self.method != "opsd":
            target_mask = loss_mask.bool()
            ext_logps = extrapolated_target(teacher_logps, student_logps, self.omega)
            ext_logps, flux_stats = calibrate_target(
                student_logps.detach(),
                teacher_logps.detach(),
                ext_logps,
                completion_ids,
                completion_mask.bool(),
                target_mask,
                omega=self.omega,
                mode="project" if self.method == "ecos" else "observe",
                variant=self.flux_variant,
                calibration=self.calibration,
            )
            target_logps = _copy_rows(ext_logps, teacher_logps, ~target_mask)

        per_token_kl = forward_kl(target_logps, student_logps, fp32=self.fp32_logps)
        weights = loss_mask.float() * loss_mask
        denom = loss_mask.sum(dim=-1).clamp_min(1.0)
        loss = ((per_token_kl * weights).sum(dim=-1) / denom).mean()
        loss = loss / self.current_gradient_accumulation_steps

        self._log_step(
            student_token_logps, teacher_token_logps, teacher_entropies, per_token_kl, loss_mask, flux_stats
        )
        return loss

    def _log_step(
        self,
        student_token_logps: torch.Tensor,
        teacher_token_logps: torch.Tensor,
        teacher_entropies: torch.Tensor,
        per_token_kl: torch.Tensor,
        loss_mask: torch.Tensor,
        flux_stats: dict[str, Any] | None,
    ) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = self._metrics[mode]
        with torch.no_grad():
            count = loss_mask.sum().clamp_min(1.0)
            delta = teacher_token_logps - student_token_logps
            kl_approx = ((-delta + torch.exp(delta) - 1) * loss_mask).sum() / count
            teacher_entropy = (teacher_entropies * loss_mask).sum() / count
            target_kl = (per_token_kl.detach() * loss_mask).sum() / count
        metrics["kl_approx"].append(self.accelerator.gather(kl_approx).nanmean().item())
        metrics["teacher_entropy"].append(self.accelerator.gather(teacher_entropy).nanmean().item())
        metrics["target_kl"].append(self.accelerator.gather(target_kl.float()).nanmean().item())
        if flux_stats is None:
            return

        device = loss_mask.device
        sums = torch.tensor([float(flux_stats[k]) for k in _FLUX_SUM_KEYS], device=device, dtype=torch.float64)
        dual_max = torch.tensor([float(flux_stats["dual_max"])], device=device, dtype=torch.float64)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(dual_max, op=dist.ReduceOp.MAX)
        agg = dict(zip(_FLUX_SUM_KEYS, sums.tolist()))
        trajectories = max(agg["trajectory_count"], 1.0)
        eligible = max(agg["eligible_count"], 1.0)
        unsafe = max(agg["unsafe_count"], 1.0)
        nonempty = max(agg["nonempty_count"], 1.0)
        positions = max(agg["position_count"], 1.0)

        metrics["flux/unsafe_frac"].append(agg["unsafe_count"] / trajectories)
        metrics["flux/teacher"].append(agg["teacher_flux_sum"] / eligible)
        metrics["flux/extrapolated"].append(agg["ext_flux_sum"] / eligible)
        metrics["flux/bound"].append(agg["bound_sum"] / eligible)
        metrics["flux/calibrated"].append(agg["calibrated_flux_sum"] / eligible)
        metrics["flux/violation"].append(agg["violation_sum"] / eligible)
        metrics["flux/correction_kl"].append(agg["correction_kl_sum"] / eligible)
        metrics["flux/dual_mean"].append(agg["dual_sum"] / unsafe)
        metrics["flux/dual_max"].append(dual_max.item())
        metrics["flux/solver_failed_frac"].append(agg["solver_failed_count"] / trajectories)
        metrics["flux/completion_entropy"].append(agg["entropy_sum"] / nonempty)
        metrics["flux/baseline_fallback_frac"].append(agg["baseline_fallback_count"] / positions)
