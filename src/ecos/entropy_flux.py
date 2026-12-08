from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist

DUAL_ITERS = 20
_MAX_BRACKET_STEPS = 32
_MAX_DUAL = float(2**24)
FLUX_VARIANTS = ("full", "no_future", "no_baseline", "no_reference")
CALIBRATIONS = ("tilt", "clip", "mix")


def _row_chunk_size(vocab_size: int, target_elements: int = 4_000_000) -> int:
    return max(1, min(256, target_elements // max(int(vocab_size), 1)))


def _check_inputs(
    student_logps: torch.Tensor,
    teacher_logps: torch.Tensor,
    ext_logps: torch.Tensor,
    sampled_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    target_mask: torch.Tensor,
) -> None:
    if student_logps.ndim != 3:
        raise ValueError(f"student_logps must have shape [B, T, V], got {tuple(student_logps.shape)}")
    if teacher_logps.shape != student_logps.shape or ext_logps.shape != student_logps.shape:
        raise ValueError("student, teacher and extrapolated log-probabilities must have identical shapes")
    expected = student_logps.shape[:2]
    for name, value in (
        ("sampled_ids", sampled_ids),
        ("completion_mask", completion_mask),
        ("target_mask", target_mask),
    ):
        if value.shape != expected:
            raise ValueError(f"{name} must have shape {tuple(expected)}, got {tuple(value.shape)}")
    if sampled_ids.numel():
        lo = int(sampled_ids.min().item())
        hi = int(sampled_ids.max().item())
        if lo < 0 or hi >= student_logps.shape[-1]:
            raise ValueError(
                f"sampled_ids outside vocabulary [0, {student_logps.shape[-1]}): min={lo}, max={hi}"
            )


def _normalize(logp_rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = torch.log_softmax(logp_rows.float(), dim=-1)
    return normalized, normalized.exp()


def token_entropies(student_logps: torch.Tensor, completion_mask: torch.Tensor) -> torch.Tensor:
    batch_size, length, vocab_size = student_logps.shape
    entropy = torch.zeros((batch_size, length), device=student_logps.device, dtype=torch.float32)
    flat_idx = completion_mask.bool().reshape(-1).nonzero(as_tuple=False).flatten()
    if flat_idx.numel() == 0:
        return entropy
    flat = student_logps.reshape(-1, vocab_size)
    entropy_flat = entropy.reshape(-1)
    chunk = _row_chunk_size(vocab_size)
    for start in range(0, flat_idx.numel(), chunk):
        idx = flat_idx[start : start + chunk]
        _, probs = _normalize(flat.index_select(0, idx))
        entropy_flat.index_copy_(0, idx, -torch.special.xlogy(probs, probs).sum(dim=-1))
    return entropy


def future_entropy(entropy: torch.Tensor, completion_mask: torch.Tensor) -> torch.Tensor:
    valid = completion_mask.bool()
    masked = entropy * valid.float()
    inclusive = torch.flip(torch.cumsum(torch.flip(masked, dims=(-1,)), dim=-1), dims=(-1,))
    return (inclusive - masked) * valid.float()


def _pad_to(value: torch.Tensor, length: int) -> torch.Tensor:
    if value.shape[0] == length:
        return value
    out = value.new_zeros(length)
    out[: value.shape[0]] = value
    return out


def leave_one_out_baseline(
    future: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    distributed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = completion_mask.bool()
    total = (future * valid.float()).sum(dim=0)
    count = valid.float().sum(dim=0)
    if distributed and dist.is_available() and dist.is_initialized():
        length = torch.tensor([future.shape[1]], device=future.device, dtype=torch.long)
        dist.all_reduce(length, op=dist.ReduceOp.MAX)
        max_length = int(length.item())
        total = _pad_to(total, max_length)
        count = _pad_to(count, max_length)
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        total = total[: future.shape[1]]
        count = count[: future.shape[1]]
    numerator = total.unsqueeze(0) - future * valid.float()
    denominator = count.unsqueeze(0) - valid.float()
    baseline = torch.where(
        valid & (denominator > 0),
        numerator / denominator.clamp_min(1.0),
        torch.zeros_like(numerator),
    )
    fallback = valid & (denominator <= 0)
    return baseline, fallback


def causal_gradient(
    student_rows: torch.Tensor,
    entropy_rows: torch.Tensor,
    advantage_rows: torch.Tensor,
    sampled_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, probs = _normalize(student_rows)
    direct = -(torch.special.xlogy(probs, probs) + probs * entropy_rows.float().unsqueeze(-1))
    causal = direct - advantage_rows.float().unsqueeze(-1) * probs
    causal.scatter_add_(
        dim=-1,
        index=sampled_rows.long().unsqueeze(-1),
        src=advantage_rows.float().unsqueeze(-1),
    )
    return probs, direct, causal


def _initial_fluxes(
    student_flat: torch.Tensor,
    teacher_flat: torch.Tensor,
    ext_flat: torch.Tensor,
    flat_idx: torch.Tensor,
    entropy_flat: torch.Tensor,
    advantage_flat: torch.Tensor,
    sampled_flat: torch.Tensor,
    *,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = student_flat.device
    teacher_direct = torch.zeros((), device=device, dtype=torch.float32)
    teacher_visit = torch.zeros_like(teacher_direct)
    ext_direct = torch.zeros_like(teacher_direct)
    ext_visit = torch.zeros_like(teacher_direct)
    g_abs_max = torch.zeros_like(teacher_direct)

    chunk = _row_chunk_size(vocab_size)
    for start in range(0, flat_idx.numel(), chunk):
        idx = flat_idx[start : start + chunk]
        adv = advantage_flat.index_select(0, idx)
        y = sampled_flat.index_select(0, idx)
        p, direct_g, causal_g = causal_gradient(
            student_flat.index_select(0, idx), entropy_flat.index_select(0, idx), adv, y
        )
        g_abs_max = torch.maximum(g_abs_max, causal_g.abs().max())

        for rows, is_ext in ((teacher_flat, False), (ext_flat, True)):
            _, q = _normalize(rows.index_select(0, idx))
            delta = q - p
            direct_row = (direct_g * delta).sum(dim=-1)
            score_row = delta.gather(-1, y.long().unsqueeze(-1)).squeeze(-1) - (p * delta).sum(dim=-1)
            visit_row = adv * score_row
            if is_ext:
                ext_direct = ext_direct + direct_row.sum()
                ext_visit = ext_visit + visit_row.sum()
            else:
                teacher_direct = teacher_direct + direct_row.sum()
                teacher_visit = teacher_visit + visit_row.sum()

    return teacher_direct + teacher_visit, ext_direct + ext_visit, g_abs_max


def _tilted_flux(
    student_flat: torch.Tensor,
    ext_flat: torch.Tensor,
    flat_idx: torch.Tensor,
    sequence_ids: torch.Tensor,
    entropy_flat: torch.Tensor,
    advantage_flat: torch.Tensor,
    sampled_flat: torch.Tensor,
    *,
    vocab_size: int,
    dual_scaled: torch.Tensor,
    g_scale: torch.Tensor,
    collect_kl: bool = False,
    write_to: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = int(dual_scaled.shape[0])
    device = student_flat.device
    flux = torch.zeros(batch_size, device=device, dtype=torch.float32)
    kl = torch.zeros_like(flux)
    chunk = _row_chunk_size(vocab_size)

    for start in range(0, flat_idx.numel(), chunk):
        idx = flat_idx[start : start + chunk]
        sid = sequence_ids[start : start + chunk]
        p, _, causal_g = causal_gradient(
            student_flat.index_select(0, idx),
            entropy_flat.index_select(0, idx),
            advantage_flat.index_select(0, idx),
            sampled_flat.index_select(0, idx),
        )
        row_scale = g_scale.index_select(0, sid).clamp_min(1.0e-8)
        row_dual = dual_scaled.index_select(0, sid)
        g_scaled = causal_g / row_scale.unsqueeze(-1)
        ext_lp, _ = _normalize(ext_flat.index_select(0, idx))
        tilted_lp = torch.log_softmax(ext_lp + row_dual.unsqueeze(-1) * g_scaled, dim=-1)
        q = tilted_lp.exp()
        row = (causal_g * (q - p)).sum(dim=-1)
        flux.scatter_add_(0, sid, row / row_scale)
        if collect_kl:
            kl.scatter_add_(0, sid, (q * (tilted_lp - ext_lp)).sum(dim=-1))
        if write_to is not None:
            write_to.index_copy_(0, idx, tilted_lp.to(write_to.dtype))

    return flux, kl


def _mixed_flux(
    student_flat: torch.Tensor,
    teacher_flat: torch.Tensor,
    ext_flat: torch.Tensor,
    flat_idx: torch.Tensor,
    sequence_ids: torch.Tensor,
    entropy_flat: torch.Tensor,
    advantage_flat: torch.Tensor,
    sampled_flat: torch.Tensor,
    *,
    vocab_size: int,
    lam: torch.Tensor,
    write_to: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = int(lam.shape[0])
    device = student_flat.device
    flux = torch.zeros(batch_size, device=device, dtype=torch.float32)
    kl = torch.zeros_like(flux)
    chunk = _row_chunk_size(vocab_size)

    for start in range(0, flat_idx.numel(), chunk):
        idx = flat_idx[start : start + chunk]
        sid = sequence_ids[start : start + chunk]
        p, _, causal_g = causal_gradient(
            student_flat.index_select(0, idx),
            entropy_flat.index_select(0, idx),
            advantage_flat.index_select(0, idx),
            sampled_flat.index_select(0, idx),
        )
        ext_lp, ext_q = _normalize(ext_flat.index_select(0, idx))
        _, teacher_q = _normalize(teacher_flat.index_select(0, idx))
        row_lam = lam.index_select(0, sid).unsqueeze(-1)
        q = (1.0 - row_lam) * ext_q + row_lam * teacher_q
        mixed_lp = q.clamp_min(torch.finfo(q.dtype).tiny).log()
        flux.scatter_add_(0, sid, (causal_g * (q - p)).sum(dim=-1))
        kl.scatter_add_(0, sid, (q * (mixed_lp - ext_lp)).sum(dim=-1))
        if write_to is not None:
            write_to.index_copy_(0, idx, mixed_lp.to(write_to.dtype))

    return flux, kl


def _solve_duals(
    student_flat: torch.Tensor,
    ext_flat: torch.Tensor,
    flat_idx: torch.Tensor,
    sequence_ids: torch.Tensor,
    entropy_flat: torch.Tensor,
    advantage_flat: torch.Tensor,
    sampled_flat: torch.Tensor,
    *,
    vocab_size: int,
    bound: torch.Tensor,
    g_scale: torch.Tensor,
    unsafe: torch.Tensor,
    dual_iters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    lo = torch.zeros_like(bound, dtype=torch.float32)
    hi = torch.ones_like(bound, dtype=torch.float32)
    bracketed = ~unsafe.clone()
    exhausted = torch.zeros_like(unsafe)
    bound_scaled = bound / g_scale.clamp_min(1.0e-8)

    def flux_at(dual_scaled: torch.Tensor) -> torch.Tensor:
        flux, _ = _tilted_flux(
            student_flat,
            ext_flat,
            flat_idx,
            sequence_ids,
            entropy_flat,
            advantage_flat,
            sampled_flat,
            vocab_size=vocab_size,
            dual_scaled=dual_scaled,
            g_scale=g_scale,
        )
        return flux

    for _ in range(_MAX_BRACKET_STEPS):
        bracketed = bracketed | (unsafe & (flux_at(hi) >= bound_scaled))
        remaining = unsafe & ~bracketed & ~exhausted
        if not bool(remaining.any().item()):
            break
        hi = torch.where(remaining, hi * 2.0, hi)
        exhausted = exhausted | (remaining & (hi > _MAX_DUAL))

    solvable = unsafe & bracketed & ~exhausted
    failed = unsafe & ~solvable
    if not solvable.any():
        return hi, ~failed

    for _ in range(max(int(dual_iters), 1)):
        mid = 0.5 * (lo + hi)
        feasible = flux_at(mid) >= bound_scaled
        hi = torch.where(solvable & feasible, mid, hi)
        lo = torch.where(solvable & ~feasible, mid, lo)
    return hi, ~failed


def _masked_sum(value: torch.Tensor, mask: torch.Tensor) -> float:
    if not mask.any():
        return 0.0
    return float(value[mask].sum().item())


@torch.no_grad()
def calibrate_target(
    student_logps: torch.Tensor,
    teacher_logps: torch.Tensor,
    ext_logps: torch.Tensor,
    sampled_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    omega: float,
    mode: str = "project",
    variant: str = "full",
    calibration: str = "tilt",
    dual_iters: int = DUAL_ITERS,
    distributed: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    mode = str(mode).lower()
    if mode not in ("observe", "project"):
        raise ValueError(f"mode must be 'observe' or 'project', got {mode!r}")
    variant = str(variant).lower()
    if variant not in FLUX_VARIANTS:
        raise ValueError(f"variant must be one of {FLUX_VARIANTS}, got {variant!r}")
    if variant != "full" and mode != "project":
        raise ValueError(f"variant={variant!r} requires mode='project'")
    calibration = str(calibration).lower()
    if calibration not in CALIBRATIONS:
        raise ValueError(f"calibration must be one of {CALIBRATIONS}, got {calibration!r}")
    if calibration != "tilt" and (mode != "project" or variant != "full"):
        raise ValueError(f"calibration={calibration!r} requires mode='project' and variant='full'")
    if not math.isfinite(float(omega)) or float(omega) < 0.0:
        raise ValueError(f"omega must be finite and non-negative, got {omega!r}")
    _check_inputs(student_logps, teacher_logps, ext_logps, sampled_ids, completion_mask, target_mask)
    if mode == "project":
        non_fp32 = [
            name
            for name, value in (
                ("student_logps", student_logps),
                ("teacher_logps", teacher_logps),
                ("ext_logps", ext_logps),
            )
            if value.dtype != torch.float32
        ]
        if non_fp32:
            raise TypeError(f"project mode requires fp32 log-probabilities; got non-fp32: {', '.join(non_fp32)}")
        if not ext_logps.is_contiguous():
            raise ValueError("project mode requires a contiguous ext_logps tensor")

    batch_size, length, vocab_size = student_logps.shape
    device = student_logps.device
    valid = completion_mask.bool()
    controlled = target_mask.bool() & valid

    entropy = token_entropies(student_logps, valid)
    future = future_entropy(entropy, valid)
    baseline, fallback = leave_one_out_baseline(future, valid, distributed=distributed)
    if variant == "no_future":
        advantage = torch.zeros_like(future)
    elif variant == "no_baseline":
        advantage = future
    else:
        advantage = future - baseline

    student_flat = student_logps.reshape(-1, vocab_size)
    teacher_flat = teacher_logps.reshape(-1, vocab_size)
    ext_flat = ext_logps.reshape(-1, vocab_size)
    entropy_flat = entropy.reshape(-1)
    advantage_flat = advantage.reshape(-1)
    sampled_flat = sampled_ids.reshape(-1)

    teacher_flux = torch.zeros(batch_size, device=device, dtype=torch.float32)
    ext_flux = torch.zeros_like(teacher_flux)
    bound = torch.zeros_like(teacher_flux)
    calibrated_flux = torch.zeros_like(teacher_flux)
    dual = torch.zeros_like(teacher_flux)
    correction_kl = torch.zeros_like(teacher_flux)
    unsafe = torch.zeros(batch_size, device=device, dtype=torch.bool)
    failed = torch.zeros(batch_size, device=device, dtype=torch.bool)

    eligible = controlled.any(dim=-1)
    apply_count = controlled.sum(dim=-1)
    offsets = torch.arange(batch_size, device=device, dtype=torch.long) * length
    g_scale = torch.ones(batch_size, device=device, dtype=torch.float32)
    rows: list[torch.Tensor | None] = [None] * batch_size

    for b in range(batch_size):
        positions = controlled[b].nonzero(as_tuple=False).flatten()
        if positions.numel() == 0:
            continue
        flat_idx = positions + offsets[b]
        rows[b] = flat_idx
        t_flux, e_flux, g_abs_max = _initial_fluxes(
            student_flat,
            teacher_flat,
            ext_flat,
            flat_idx,
            entropy_flat,
            advantage_flat,
            sampled_flat,
            vocab_size=vocab_size,
        )
        teacher_flux[b] = t_flux
        ext_flux[b] = e_flux
        if variant == "no_reference":
            bound[b] = 0.0
        else:
            bound[b] = (1.0 + float(omega)) * torch.minimum(teacher_flux[b], torch.zeros_like(teacher_flux[b]))
        calibrated_flux[b] = ext_flux[b]

        tol = 1.0e-6 * torch.maximum(torch.ones_like(bound[b]), bound[b].abs())
        unsafe[b] = ext_flux[b] < (bound[b] - tol)
        if not bool(unsafe[b].item()):
            continue
        g_scale[b] = g_abs_max.clamp_min(1.0e-8)

    def gather_rows(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat_parts, sequence_parts = [], []
        for b in selected.nonzero(as_tuple=False).flatten().tolist():
            flat_idx = rows[b]
            if flat_idx is None:
                raise RuntimeError(f"trajectory {b} has no supervised positions")
            flat_parts.append(flat_idx)
            sequence_parts.append(torch.full((flat_idx.numel(),), b, device=device, dtype=torch.long))
        return torch.cat(flat_parts), torch.cat(sequence_parts)

    dual_scaled = torch.zeros_like(dual)
    if unsafe.any() and calibration == "tilt":
        solve_idx, solve_sid = gather_rows(unsafe)
        dual_scaled, solve_ok = _solve_duals(
            student_flat,
            ext_flat,
            solve_idx,
            solve_sid,
            entropy_flat,
            advantage_flat,
            sampled_flat,
            vocab_size=vocab_size,
            bound=bound,
            g_scale=g_scale,
            unsafe=unsafe,
            dual_iters=dual_iters,
        )
        failed = unsafe & ~solve_ok
        solved = unsafe & solve_ok
        dual[solved] = dual_scaled[solved] / g_scale[solved]

    if failed.any() and mode == "project":
        raise RuntimeError(
            f"entropy-flux calibration failed to bracket a feasible target for trajectories "
            f"{failed.nonzero(as_tuple=False).flatten().tolist()}"
        )

    solved = unsafe & ~failed
    if solved.any():
        final_idx, final_sid = gather_rows(solved)
        write_to = ext_flat if mode == "project" else None
        if calibration == "tilt":
            post_flux, kl = _tilted_flux(
                student_flat,
                ext_flat,
                final_idx,
                final_sid,
                entropy_flat,
                advantage_flat,
                sampled_flat,
                vocab_size=vocab_size,
                dual_scaled=dual_scaled,
                g_scale=g_scale,
                collect_kl=True,
                write_to=write_to,
            )
            calibrated_flux[solved] = post_flux[solved] * g_scale[solved]
        else:
            if calibration == "clip":
                lam = torch.ones_like(bound)
            else:
                lam = ((bound - ext_flux) / (teacher_flux - ext_flux).clamp_min(1.0e-12)).clamp(0.0, 1.0)
            post_flux, kl = _mixed_flux(
                student_flat,
                teacher_flat,
                ext_flat,
                final_idx,
                final_sid,
                entropy_flat,
                advantage_flat,
                sampled_flat,
                vocab_size=vocab_size,
                lam=lam,
                write_to=write_to,
            )
            calibrated_flux[solved] = post_flux[solved]
        correction_kl[solved] = kl[solved] / apply_count[solved].float().clamp_min(1.0)

    nonempty = valid.any(dim=-1)
    violation = (bound - ext_flux).clamp_min(0.0)
    sequence_entropy = (entropy * valid.float()).sum(dim=-1)
    stats: dict[str, Any] = {
        "trajectory_count": int(batch_size),
        "nonempty_count": int(nonempty.sum().item()),
        "eligible_count": int(eligible.sum().item()),
        "unsafe_count": int(unsafe.sum().item()),
        "solver_failed_count": int(failed.sum().item()),
        "teacher_flux_sum": _masked_sum(teacher_flux, eligible),
        "ext_flux_sum": _masked_sum(ext_flux, eligible),
        "bound_sum": _masked_sum(bound, eligible),
        "calibrated_flux_sum": _masked_sum(calibrated_flux, eligible),
        "violation_sum": _masked_sum(violation, eligible),
        "correction_kl_sum": _masked_sum(correction_kl, eligible),
        "dual_sum": _masked_sum(dual, unsafe),
        "dual_max": float(dual.max().item()) if dual.numel() else 0.0,
        "entropy_sum": _masked_sum(sequence_entropy, nonempty),
        "position_count": int(valid.sum().item()),
        "baseline_fallback_count": int(fallback.sum().item()),
    }
    return ext_logps, stats


__all__ = [
    "CALIBRATIONS",
    "DUAL_ITERS",
    "FLUX_VARIANTS",
    "calibrate_target",
    "causal_gradient",
    "future_entropy",
    "leave_one_out_baseline",
    "token_entropies",
]
