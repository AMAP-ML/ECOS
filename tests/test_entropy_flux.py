import pytest
import torch

from ecos import calibrate_target


def make_batch(batch_size=16, length=10, vocab_size=128, sharpen=5.0, seed=0):
    generator = torch.Generator().manual_seed(seed)
    student = torch.log_softmax(0.3 * torch.randn(batch_size, length, vocab_size, generator=generator), dim=-1).float()
    sampled = torch.multinomial(student.exp().reshape(-1, vocab_size), 1, generator=generator).reshape(
        batch_size, length
    )
    peak = (sampled + 1) % vocab_size
    onehot = torch.zeros(batch_size, length, vocab_size)
    onehot.scatter_(-1, peak.unsqueeze(-1), 1.0)
    teacher = torch.log_softmax(student + 1.5 * onehot, dim=-1).float()
    ext = torch.log_softmax(student + sharpen * onehot, dim=-1).float().contiguous()
    mask = torch.ones(batch_size, length)
    return student, teacher, ext, sampled, mask


def run(student, teacher, ext, sampled, mask, omega, mode="project", **kwargs):
    return calibrate_target(
        student, teacher, ext, sampled, mask, mask, omega=omega, mode=mode, distributed=False, **kwargs
    )


@pytest.mark.parametrize("sharpen", [3.0, 5.0, 8.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_calibration_meets_bound(sharpen, seed):
    student, teacher, ext, sampled, mask = make_batch(sharpen=sharpen, seed=seed)
    _, stats = run(student, teacher, ext.clone().contiguous(), sampled, mask, omega=1.0)
    assert stats["solver_failed_count"] == 0
    assert stats["calibrated_flux_sum"] >= stats["bound_sum"] - 1e-3


def test_calibration_is_exercised():
    student, teacher, ext, sampled, mask = make_batch(sharpen=5.0, seed=0)
    _, stats = run(student, teacher, ext.clone().contiguous(), sampled, mask, omega=1.0)
    assert stats["unsafe_count"] > 0
    assert stats["correction_kl_sum"] > 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_omega_zero_reduces_to_teacher(seed):
    student, teacher, _, sampled, mask = make_batch(seed=seed)
    target, stats = run(student, teacher, teacher.clone().contiguous(), sampled, mask, omega=0.0)
    assert stats["unsafe_count"] == 0
    assert torch.allclose(target, teacher, atol=1e-4)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_safe_target_is_unchanged(seed):
    student, teacher, _, sampled, mask = make_batch(seed=seed)
    ext = teacher.clone().contiguous()
    before = ext.clone()
    target, stats = run(student, teacher, ext, sampled, mask, omega=0.5)
    assert stats["unsafe_count"] == 0
    assert torch.equal(target, before)


def test_observe_does_not_modify_target():
    student, teacher, ext, sampled, mask = make_batch(sharpen=5.0, seed=0)
    before = ext.clone()
    target, stats = run(student, teacher, ext, sampled, mask, omega=1.0, mode="observe")
    assert stats["unsafe_count"] > 0
    assert torch.equal(target, before)


@pytest.mark.parametrize("calibration", ["clip", "mix"])
def test_closed_form_calibrations_meet_bound(calibration):
    student, teacher, ext, sampled, mask = make_batch(sharpen=5.0, seed=1)
    _, stats = run(student, teacher, ext.clone().contiguous(), sampled, mask, omega=1.0, calibration=calibration)
    assert stats["unsafe_count"] > 0
    assert stats["calibrated_flux_sum"] >= stats["bound_sum"] - 1e-3


@pytest.mark.parametrize("variant", ["no_future", "no_baseline", "no_reference"])
def test_ablation_variants_run(variant):
    student, teacher, ext, sampled, mask = make_batch(sharpen=5.0, seed=2)
    target, stats = run(student, teacher, ext.clone().contiguous(), sampled, mask, omega=1.0, variant=variant)
    assert torch.isfinite(target).all()
    assert stats["solver_failed_count"] == 0


def test_rejects_bad_inputs():
    student, teacher, ext, sampled, mask = make_batch(seed=0)
    with pytest.raises(ValueError):
        run(student, teacher, ext.clone().contiguous(), sampled[:, :-1], mask, omega=0.5)
    with pytest.raises(ValueError):
        run(student, teacher, ext.clone().contiguous(), sampled, mask, omega=-0.1)
    with pytest.raises(TypeError):
        run(student, teacher, ext.clone().contiguous().bfloat16(), sampled, mask, omega=0.5)
