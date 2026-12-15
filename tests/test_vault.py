"""Tests for AES-256-GCM encrypted TemplateVault and lockout persistence."""

from __future__ import annotations

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from recognizeme.embedder import cosine_similarity, l2_normalize
from recognizeme.vault import TemplateVault


def _rand_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.normal(size=dim).astype(np.float32))


def test_encrypt_decrypt_roundtrip(tmp_path) -> None:
    vault = TemplateVault(tmp_path / "vault")
    v1 = _rand_vec(1)
    v2 = l2_normalize(v1 + 0.05 * _rand_vec(2))
    saved = vault.save_slot("primary", [v1, v2])

    enc_bytes = (tmp_path / "vault" / "primary.enc").read_bytes()
    assert b"original_samples" not in enc_bytes

    loaded = vault.load_slot("primary")
    assert loaded is not None
    assert loaded.slot == "primary"
    assert len(loaded.original_samples) == 2
    assert np.allclose(loaded.original_centroid, saved.original_centroid, atol=1e-5)
    assert loaded.evolved_centroid is None


def test_wrong_key_and_tampering_fail(tmp_path) -> None:
    vault = TemplateVault(tmp_path / "vault")
    vault.save_slot("primary", [_rand_vec(10)])

    orig_key = vault.key_path.read_bytes()
    vault.key_path.write_bytes(b"\x01" * 32)
    with pytest.raises(InvalidTag):
        vault.load_slot("primary")

    vault.key_path.write_bytes(orig_key)
    enc_path = tmp_path / "vault" / "primary.enc"
    tampered = bytearray(enc_path.read_bytes())
    tampered[-1] ^= 0xFF
    enc_path.write_bytes(bytes(tampered))
    with pytest.raises(InvalidTag):
        vault.load_slot("primary")


def test_gradual_evolution_and_anti_drift(tmp_path) -> None:
    vault = TemplateVault(tmp_path / "vault")
    base = _rand_vec(20)
    vault.save_slot("primary", [base])

    near = l2_normalize(base + 0.1 * _rand_vec(21))
    assert vault.evolve("primary", near, alpha=0.08, anti_drift_floor=0.82) is True
    loaded = vault.load_slot("primary")
    assert loaded is not None and loaded.evolved_centroid is not None
    assert cosine_similarity(loaded.evolved_centroid, loaded.original_centroid) >= 0.82

    opposite = -base
    assert vault.evolve("primary", opposite, alpha=0.95, anti_drift_floor=0.82) is False

    assert vault.restore_original("primary") is True
    restored = vault.load_slot("primary")
    assert restored is not None and restored.evolved_centroid is None


def test_remove_primary_promotes_alternate(tmp_path) -> None:
    vault = TemplateVault(tmp_path / "vault")
    p_vec = _rand_vec(30)
    a_vec = _rand_vec(31)
    vault.save_slot("primary", [p_vec])
    vault.save_slot("alternate", [a_vec])

    assert vault.remove_slot("primary") is True
    assert vault.list_slots() == ["primary"]
    promoted = vault.load_slot("primary")
    assert promoted is not None
    assert cosine_similarity(promoted.original_centroid, a_vec) > 0.999


def test_lockout_state_transitions(tmp_path) -> None:
    vault = TemplateVault(tmp_path / "vault")
    s1 = vault.record_failure(2, "mismatch")
    assert s1.consecutive_failures == 1 and s1.locked_out is False
    s2 = vault.record_failure(2, "spoof")
    assert s2.consecutive_failures == 2 and s2.locked_out is True

    reset = vault.reset_lockout()
    assert reset.consecutive_failures == 0 and reset.locked_out is False

    vault.record_failure(2)
    ok = vault.record_success("face:primary")
    assert ok.consecutive_failures == 0 and ok.locked_out is False and ok.last_unlock_ts > 0
