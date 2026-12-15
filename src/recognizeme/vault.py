"""AES-256-GCM encrypted face template vault and persistent lockout state."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .embedder import cosine_similarity, l2_normalize

VALID_SLOTS = ("primary", "alternate")


@dataclass
class SlotTemplate:
    slot: str
    created_at: str
    updated_at: str
    original_samples: list[np.ndarray]
    original_centroid: np.ndarray
    evolved_centroid: Optional[np.ndarray] = None

    def vectors_for_matching(self) -> list[np.ndarray]:
        vecs = list(self.original_samples) + [self.original_centroid]
        if self.evolved_centroid is not None:
            vecs.append(self.evolved_centroid)
        return vecs


@dataclass
class LockoutState:
    consecutive_failures: int = 0
    locked_out: bool = False
    last_unlock_ts: float = 0.0
    last_event: str = ""


def _atomic_write(path: Path, data: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TemplateVault:
    """Stores encrypted face embeddings locally with AES-256-GCM and anti-drift evolution."""

    def __init__(self, vault_dir: str | Path) -> None:
        self.vault_dir = Path(vault_dir)
        self.key_path = self.vault_dir / "vault.key"
        self.state_path = self.vault_dir / "state.json"

    def _ensure_dir(self) -> None:
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.vault_dir, 0o700)

    def _get_or_create_key(self) -> bytes:
        self._ensure_dir()
        if self.key_path.is_file():
            key = self.key_path.read_bytes()
            if len(key) != 32:
                raise ValueError("Corrupted vault.key length")
            return key
        key = AESGCM.generate_key(bit_length=256)
        _atomic_write(self.key_path, key, mode=0o600)
        return key

    def _load_key_if_present(self) -> Optional[bytes]:
        if not self.key_path.is_file():
            return None
        key = self.key_path.read_bytes()
        if len(key) != 32:
            raise ValueError("Corrupted vault.key length")
        return key

    def _slot_path(self, slot: str) -> Path:
        if slot not in VALID_SLOTS:
            raise ValueError(f"Invalid slot '{slot}'; expected one of {VALID_SLOTS}")
        return self.vault_dir / f"{slot}.enc"

    def _write_slot_obj(self, tmpl: SlotTemplate) -> None:
        key = self._get_or_create_key()
        payload = {
            "slot": tmpl.slot,
            "created_at": tmpl.created_at,
            "updated_at": tmpl.updated_at,
            "original_samples": [v.tolist() for v in tmpl.original_samples],
            "original_centroid": tmpl.original_centroid.tolist(),
            "evolved_centroid": (
                tmpl.evolved_centroid.tolist() if tmpl.evolved_centroid is not None else None
            ),
        }
        nonce = os.urandom(12)
        ct = AESGCM(key).encrypt(nonce, json.dumps(payload).encode("utf-8"), tmpl.slot.encode("utf-8"))
        _atomic_write(self._slot_path(tmpl.slot), nonce + ct, mode=0o600)

    def save_slot(self, slot: str, samples: list[np.ndarray]) -> SlotTemplate:
        if not samples:
            raise ValueError("Cannot save empty sample list")
        normed = [l2_normalize(s) for s in samples]
        centroid = l2_normalize(np.mean(np.stack(normed, axis=0), axis=0))
        now = _now_iso()
        tmpl = SlotTemplate(
            slot=slot,
            created_at=now,
            updated_at=now,
            original_samples=normed,
            original_centroid=centroid,
            evolved_centroid=None,
        )
        self._write_slot_obj(tmpl)
        return tmpl

    def load_slot(self, slot: str) -> Optional[SlotTemplate]:
        path = self._slot_path(slot)
        if not path.is_file():
            return None
        key = self._load_key_if_present()
        if key is None:
            raise FileNotFoundError("vault.key missing while encrypted template exists")
        raw = path.read_bytes()
        if len(raw) < 13:
            raise ValueError(f"Truncated template file: {path}")
        nonce, ct = raw[:12], raw[12:]
        plain = AESGCM(key).decrypt(nonce, ct, slot.encode("utf-8"))
        data = json.loads(plain.decode("utf-8"))
        evolved_raw = data.get("evolved_centroid")
        return SlotTemplate(
            slot=data["slot"],
            created_at=data["created_at"],
            updated_at=data["updated_at"],
            original_samples=[l2_normalize(np.array(v, dtype=np.float32)) for v in data["original_samples"]],
            original_centroid=l2_normalize(np.array(data["original_centroid"], dtype=np.float32)),
            evolved_centroid=(
                l2_normalize(np.array(evolved_raw, dtype=np.float32))
                if evolved_raw is not None
                else None
            ),
        )

    def list_slots(self) -> list[str]:
        return [s for s in VALID_SLOTS if self._slot_path(s).is_file()]

    def has_templates(self) -> bool:
        return bool(self.list_slots())

    def load_all(self) -> list[SlotTemplate]:
        result: list[SlotTemplate] = []
        for slot in self.list_slots():
            tmpl = self.load_slot(slot)
            if tmpl is not None:
                result.append(tmpl)
        return result

    def evolve(
        self, slot: str, new_embedding: np.ndarray, alpha: float = 0.08, anti_drift_floor: float = 0.82
    ) -> bool:
        tmpl = self.load_slot(slot)
        if tmpl is None:
            return False
        base = tmpl.evolved_centroid if tmpl.evolved_centroid is not None else tmpl.original_centroid
        candidate = l2_normalize((1.0 - alpha) * base + alpha * l2_normalize(new_embedding))
        if cosine_similarity(candidate, tmpl.original_centroid) < anti_drift_floor:
            return False
        tmpl.evolved_centroid = candidate
        tmpl.updated_at = _now_iso()
        self._write_slot_obj(tmpl)
        return True

    def restore_original(self, slot: str) -> bool:
        tmpl = self.load_slot(slot)
        if tmpl is None:
            return False
        tmpl.evolved_centroid = None
        tmpl.updated_at = _now_iso()
        self._write_slot_obj(tmpl)
        return True

    def remove_slot(self, slot: str) -> bool:
        path = self._slot_path(slot)
        if not path.is_file():
            return False
        path.unlink()
        if slot == "primary":
            alt = self.load_slot("alternate")
            if alt is not None:
                alt.slot = "primary"
                alt.updated_at = _now_iso()
                self._write_slot_obj(alt)
                self._slot_path("alternate").unlink(missing_ok=True)
        return True

    def load_state(self) -> LockoutState:
        if not self.state_path.is_file():
            return LockoutState()
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return LockoutState(
                consecutive_failures=int(data.get("consecutive_failures", 0)),
                locked_out=bool(data.get("locked_out", False)),
                last_unlock_ts=float(data.get("last_unlock_ts", 0.0)),
                last_event=str(data.get("last_event", "")),
            )
        except Exception:
            return LockoutState()

    def _save_state(self, state: LockoutState) -> None:
        self._ensure_dir()
        _atomic_write(self.state_path, json.dumps(asdict(state), indent=2).encode("utf-8"), mode=0o600)

    def record_failure(self, max_failed_attempts: int, reason: str = "mismatch") -> LockoutState:
        state = self.load_state()
        state.consecutive_failures += 1
        state.last_event = reason
        if state.consecutive_failures >= max(1, max_failed_attempts):
            state.locked_out = True
        self._save_state(state)
        return state

    def record_success(self, event: str = "matched") -> LockoutState:
        state = LockoutState(
            consecutive_failures=0,
            locked_out=False,
            last_unlock_ts=time.time(),
            last_event=event,
        )
        self._save_state(state)
        return state

    def reset_lockout(self) -> LockoutState:
        state = self.load_state()
        state.consecutive_failures = 0
        state.locked_out = False
        state.last_event = "reset"
        self._save_state(state)
        return state
