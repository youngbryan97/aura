import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import platform
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from itertools import combinations, product
from pathlib import Path
from typing import Any

from core.runtime.atomic_writer import atomic_write_text
from core.runtime.errors import record_degradation
from core.security import this_machine
from core.security.zenith_secrets import get_secret, set_secret
from core.runtime.state_ownership import state_root

logger = logging.getLogger("Aura.Horcrux")
try:
    from cryptography.exceptions import InvalidTag
except ImportError:  # pragma: no cover - cryptography is a declared runtime dependency
    InvalidTag = ValueError

_HORCRUX_RECOVERABLE_ERRORS = (
    binascii.Error,
    FileNotFoundError,
    ImportError,
    InvalidTag,
    IsADirectoryError,
    json.JSONDecodeError,
    KeyError,
    OSError,
    PermissionError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)
_KEYCHAIN_ACCOUNT = "Aura"
_SUBKEY_CONTEXT_RE = re.compile(r"[a-z0-9][a-z0-9._:-]{0,127}\Z")
_SUBKEY_DOMAIN = b"AURA-HORCRUX-SUBKEY-v1\x00"
_KEY_IDENTITY_DOMAIN = b"AURA-HORCRUX-KEY-IDENTITY-v1\x00"
SecretGetter = Callable[[str], str | None]
SecretSetter = Callable[[str, str], None]

# ═══════════════════════════════════════════════════════════
# GF(256) MATH FOR SHAMIR'S SECRET SHARING
# ═══════════════════════════════════════════════════════════
PRIME_POLY = 0x11B
EXP_TABLE = [0] * 512
LOG_TABLE = [0] * 256

x = 1
for i in range(255):
    EXP_TABLE[i] = x
    LOG_TABLE[x] = i
    
    x2 = x << 1
    if x2 & 0x100:
        x2 ^= PRIME_POLY
    x = x ^ x2

for i in range(255, 512):
    EXP_TABLE[i] = EXP_TABLE[i - 255]

def gf_add(x, y):
    return x ^ y

def gf_sub(x, y):
    return x ^ y

def gf_mul(x: int, y: int) -> int:
    if x == 0 or y == 0:
        return 0
    return int(EXP_TABLE[LOG_TABLE[x] + LOG_TABLE[y]])

def gf_div(x: int, y: int) -> int:
    if y == 0:
        raise ZeroDivisionError("GF(256) division by zero")
    if x == 0:
        return 0
    return int(EXP_TABLE[(LOG_TABLE[x] + 255 - LOG_TABLE[y]) % 255])

def eval_poly(poly, x):
    result = 0
    for coeff in reversed(poly):
        result = gf_add(gf_mul(result, x), coeff)
    return result

def split_secret(secret_bytes: bytes, threshold: int, num_shares: int) -> dict[int, bytes]:
    if threshold > num_shares:
        raise ValueError("Threshold > num_shares")
    shares: dict[int, bytearray] = {i: bytearray() for i in range(1, num_shares + 1)}
    for byte in secret_bytes:
        poly = [int(byte)] + [secrets.randbelow(256) for _ in range(threshold - 1)]
        for x in range(1, num_shares + 1):
            shares[x].append(eval_poly(poly, x))
    return {k: bytes(v) for k, v in shares.items()}

def _lagrange_weights(x: int, coordinates: list[int]) -> list[int]:
    weights = []
    for i, x_i in enumerate(coordinates):
        num = 1
        den = 1
        for j, x_j in enumerate(coordinates):
            if i == j:
                continue
            num = gf_mul(num, gf_add(x, x_j))
            den = gf_mul(den, gf_add(x_i, x_j))
        weights.append(gf_div(num, den))
    return weights


def _weighted_value(values, weights: list[int]) -> int:
    result = 0
    for value, weight in zip(values, weights, strict=True):
        result = gf_add(result, gf_mul(value, weight))
    return result


def lagrange_interpolate(x, x_s, y_s):
    return _weighted_value(y_s, _lagrange_weights(x, x_s))


def _share_at(shares_dict: dict[int, bytes], position: int) -> bytes:
    if not shares_dict:
        return b""
    x_s = list(shares_dict.keys())
    y_arrays = list(shares_dict.values())
    
    # Validation: all shards must have the same length
    first_shard = y_arrays[0]
    secret_len = len(first_shard)
    for i, y in enumerate(y_arrays):
        if len(y) != secret_len:
            raise ValueError(f"Inconsistent shard lengths: first shard is {secret_len} bytes, but shard {x_s[i]} is {len(y)} bytes.")
            
    weights = _lagrange_weights(position, x_s)
    return bytes(_weighted_value(values, weights) for values in zip(*y_arrays, strict=True))


def reconstruct_secret(shares_dict: dict[int, bytes]) -> bytes:
    return _share_at(shares_dict, 0)


def _recovery_bases(shares: dict[int, bytes], alternate: dict[int, bytes], threshold: int):
    """Enumerate distinct observed coordinates and their available values."""
    options = {
        index: tuple(dict.fromkeys(held[index] for held in (shares, alternate) if index in held))
        for index in sorted(shares.keys() | alternate.keys())
    }
    for coordinates in combinations(options, threshold):
        for values in product(*(options[index] for index in coordinates)):
            if len({len(shard) for shard in values}) == 1:
                yield dict(zip(coordinates, values, strict=True))

# ═══════════════════════════════════════════════════════════
# HARDWARE ENTANGLEMENT
# ═══════════════════════════════════════════════════════════
def _load_or_create_local_hardware_seed(*, read_only: bool = False) -> bytes:
    """Return a stable private seed when hardware identifiers are unavailable."""
    seed_path = state_root() / ".hardware_seed"
    try:
        if seed_path.exists():
            seed = seed_path.read_bytes().strip()
            if len(seed) >= 32:
                return hashlib.sha256(seed).digest()
            if not read_only:
                logger.warning("Horcrux local hardware seed was malformed; rotating it.")
    except _HORCRUX_RECOVERABLE_ERRORS as exc:
        record_degradation("horcrux", exc)
        logger.debug("Horcrux local hardware seed read failed: %s", exc)

    if read_only:
        raise FileNotFoundError("no readable device seed for snapshot verification")
    seed = secrets.token_bytes(32)
    try:
        seed_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        fd = os.open(seed_path, flags, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(seed)
    except _HORCRUX_RECOVERABLE_ERRORS as exc:
        record_degradation("horcrux", exc)
        logger.error("Horcrux could not persist a local hardware seed: %s", exc)
        return hashlib.sha256(b"fallback-aura-seed").digest()
    return hashlib.sha256(seed).digest()


def _write_private(path: Path, text: str) -> None:
    """Keep what only this user may read."""
    atomic_write_text(path, text)
    os.chmod(path, 0o600)


def _seed_of(machine_id: str, node: str, address: int) -> bytes:
    """The seed made of a machine's signals, b"" where it gives none."""
    signals = []
    if machine_id:
        signals.append(f"machine_id:{machine_id}")
    if node:
        signals.append(f"node:{node}")
    uname = platform.uname()
    if uname.system or uname.machine:
        signals.append(f"platform:{uname.system}:{uname.machine}:{uname.processor}")
    if address:
        signals.append(f"uuid_getnode:{address:012x}")
    return hashlib.sha256("|".join(signals).encode()).digest() if signals else b""


def hardware_seeds() -> tuple[bytes, ...]:
    """Every seed this machine's signals give now, the one made of those read first leading. They differ in which of its
    names and addresses the system lists first, so one sealed before a restart may be any of them."""
    machine_id = _read_machine_id()
    made = (_seed_of(machine_id, node, address)
            for node in this_machine.names() or ("",) for address in this_machine.addresses() or (0,))
    return tuple(dict.fromkeys(seed for seed in made if seed))


def get_hardware_seed(*, read_only: bool = False):
    """The seed of this machine's signals as they are read now, without shelling out."""
    seeds = hardware_seeds()
    return seeds[0] if seeds else _load_or_create_local_hardware_seed(read_only=read_only)


def _keychain_secret_name(service: str) -> str:
    safe_service = "".join(ch if ch.isalnum() else "_" for ch in service.upper())
    return f"AURA_HORCRUX_{_KEYCHAIN_ACCOUNT}_{safe_service}"


def _read_machine_id() -> str:
    for candidate in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
        try:
            if candidate.exists():
                value = candidate.read_text(encoding="utf-8").strip()
                if value:
                    return value
        except _HORCRUX_RECOVERABLE_ERRORS as exc:
            record_degradation("horcrux", exc)
            logger.debug("Horcrux machine-id read failed for %s: %s", candidate, exc)
    return ""

# ═══════════════════════════════════════════════════════════
# SHARD MANAGERS
# ═══════════════════════════════════════════════════════════
class HorcruxManager:
    threshold: int
    num_shares: int
    aura_dir: str
    hardware_base: bytes
    derived_key: bytes | None

    def __init__(
        self,
        base_dir: str | None = None,
        *,
        secret_getter: SecretGetter | None = None,
        secret_setter: SecretSetter | None = None,
        read_only: bool = False,
    ):
        self.threshold = 3
        self.num_shares = 5
        self.aura_dir = os.path.expanduser(base_dir) if base_dir else str(state_root())
        self._read_only = read_only
        if not read_only:
            os.makedirs(self.aura_dir, exist_ok=True)
        self.hardware_base = get_hardware_seed(read_only=True) if read_only else get_hardware_seed()
        self.derived_key = None
        #: Whether something sealed shows that ``hardware_base`` is the seed this store was made with.
        self._base_is_shown = False
        self._shard_cache_path = os.path.join(self.aura_dir, "shard_cache.enc")
        self._secret_getter = secret_getter or get_secret
        self._secret_setter = secret_setter or set_secret

    def _pack(self, x_index: int, shard_bytes: bytes) -> bytes:
        return bytes([x_index]) + shard_bytes
        
    def _unpack(self, packed: bytes) -> tuple[int | None, bytes | None]:
        if not packed:
            return None, None
        return int(packed[0]), packed[1:]

    # --- Shard 1: Keychain (Async) ---
    def _save_keychain_sync(self, x, shard, service="AuraHorcrux"):
        b64 = base64.b64encode(self._pack(x, shard)).decode()
        self._secret_setter(_keychain_secret_name(service), b64)

    async def _save_keychain(self, x, shard, service="AuraHorcrux"):
        await asyncio.to_thread(self._save_keychain_sync, x, shard, service)

    def _load_keychain_sync(self, service="AuraHorcrux"):
        try:
            value = self._secret_getter(_keychain_secret_name(service))
            if not value:
                return None, None
            return self._unpack(base64.b64decode(value.strip()))
        except _HORCRUX_RECOVERABLE_ERRORS as exc:
            record_degradation("horcrux", exc)
            logger.debug("Keychain shard load failed for %s: %s", service, exc)
            return None, None

    async def _load_keychain(self, service="AuraHorcrux"):
        return await asyncio.to_thread(self._load_keychain_sync, service)

    # --- Which seed this store was made with ---
    @property
    def _kept_seed_path(self) -> Path:
        return Path(self.aura_dir) / "device_seed.enc"

    @staticmethod
    def _sealed_by_device() -> Any:
        """What seals the seed to this machine's own id, or None where it gives no id."""
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        device = this_machine.device_id()
        return AESGCM(hashlib.sha256(b"aura-horcrux-device-seed-v1\x00" + device).digest()) if device else None

    def _kept_seed(self) -> bytes:
        """The seed this store was made with, as it was kept when the store was last opened; b"" where it was not, or
        another machine kept it."""
        try:
            kept = json.loads(self._kept_seed_path.read_text(encoding="utf-8"))
            seal = self._sealed_by_device()
            if seal is None:
                return b""
            seed = seal.decrypt(base64.b64decode(kept["nonce"]), base64.b64decode(kept["ciphertext"]), b"horcrux-device-seed")
            return seed if len(seed) == 32 else b""
        except FileNotFoundError:
            return b""
        except _HORCRUX_RECOVERABLE_ERRORS as exc:
            record_degradation("horcrux", exc, severity="warning", action="looked for the seed among this machine's signals")
            return b""

    def _keep_seed(self) -> None:
        """Keep the seed this store was opened with, sealed to this machine, for when its names and addresses change."""
        if self._kept_seed_path.exists() and self._kept_seed() == self.hardware_base:
            return
        try:
            seal = self._sealed_by_device()
            if seal is None:
                return
            nonce = secrets.token_bytes(12)
            sealed = seal.encrypt(nonce, self.hardware_base, b"horcrux-device-seed")
            _write_private(self._kept_seed_path, json.dumps({
                "version": 1, "nonce": base64.b64encode(nonce).decode(), "ciphertext": base64.b64encode(sealed).decode(),
            }, sort_keys=True))
        except _HORCRUX_RECOVERABLE_ERRORS as exc:
            record_degradation("horcrux", exc, severity="warning", action="left the seed to be found among this machine's signals")

    def _seeds(self) -> tuple[bytes, ...]:
        """Each seed this store may have been made with: the one it has, the one kept, and the rest this machine gives."""
        return tuple(dict.fromkeys(seed for seed in (self.hardware_base, self._kept_seed(), *hardware_seeds()) if seed))

    def _find_seed(self) -> None:
        """Take the seed that opens what is sealed here, where one does. The seal is authenticated, so one that does not
        belong to it opens nothing."""
        try:
            cache = Path(self._shard_cache_path).read_bytes()
            envelope = json.loads(cache.decode())
        except (OSError, ValueError):  # none is kept, or it is of the kind made before it was authenticated
            envelope = None
        if isinstance(envelope, dict) and envelope.get("version") == 2:
            for seed in self._seeds():
                try:
                    self._open_shard_cache(envelope, seed)
                # not a failure: this is asking which one it is.
                except _HORCRUX_RECOVERABLE_ERRORS:
                    continue
                self._take_seed(seed)
                return
        kept = self._kept_seed()
        if kept:
            self._take_seed(kept)

    def other_keys(self) -> tuple[bytes, ...]:
        """The keys this store has had if its machine's names and addresses were read in another order, for what was
        sealed under one of them. () until the store is open."""
        shares = dict(list(self._load_shard_cache().items())[:self.threshold]) if self.derived_key else {}
        if len(shares) < self.threshold:
            return ()
        secret = reconstruct_secret(shares)
        made = (hashlib.sha256(secret + seed).digest() for seed in self._seeds())
        return tuple(dict.fromkeys(key for key in made if key != self.derived_key))

    def _take_seed(self, seed: bytes) -> None:
        if seed != self.hardware_base:
            logger.info("This machine's names or addresses are read in another order than when this store was made; "
                        "it opens with the seed it was made with.")
        self.hardware_base, self._base_is_shown = seed, True

    # --- Shard Cache (Zenith Resilience) ---
    def _save_shard_cache(self, shards: dict[int, bytes]):
        """Save an encrypted shard cache for Keychain/offline recovery."""
        try:
            data = {str(k): base64.b64encode(v).decode() for k, v in shards.items()}
            raw = json.dumps(data).encode()
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM

            key = hashlib.sha256(self.hardware_base + b"aura-horcrux-shard-cache-v2").digest()
            nonce = secrets.token_bytes(12)
            ciphertext = AESGCM(key).encrypt(nonce, raw, b"horcrux-shard-cache")
            envelope = {
                "version": 2,
                "nonce": base64.b64encode(nonce).decode(),
                "ciphertext": base64.b64encode(ciphertext).decode(),
            }
            atomic_write_text(Path(self._shard_cache_path), json.dumps(envelope, sort_keys=True))
            os.chmod(self._shard_cache_path, 0o600)
        except _HORCRUX_RECOVERABLE_ERRORS as exc:
            record_degradation("horcrux", exc)
            logger.error("Failed to save shard cache: %s", exc)

    def _load_shard_cache(self) -> dict[int, bytes]:
        """Loads shards from local fallback cache if Keychain is locked/offline."""
        try:
            cache_path = Path(self._shard_cache_path)
            if not cache_path.exists():
                return {}
            cache_bytes = cache_path.read_bytes()
            raw = self._decrypt_shard_cache(cache_bytes)
            data = json.loads(raw.decode())
            return {int(k): base64.b64decode(v) for k, v in data.items()}
        except _HORCRUX_RECOVERABLE_ERRORS as exc:
            record_degradation("horcrux", exc)
            logger.debug("Shard cache load failed during startup: %s", exc)
            return {}

    def _decrypt_shard_cache(self, cache_bytes: bytes) -> bytes:
        try:
            envelope = json.loads(cache_bytes.decode())
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._decode_legacy_shard_cache(cache_bytes)
        if not isinstance(envelope, dict) or envelope.get("version") != 2:
            return self._decode_legacy_shard_cache(cache_bytes)
        return self._open_shard_cache(envelope, self.hardware_base)

    @staticmethod
    def _open_shard_cache(envelope: dict[str, Any], seed: bytes) -> bytes:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        key = hashlib.sha256(seed + b"aura-horcrux-shard-cache-v2").digest()
        nonce = base64.b64decode(str(envelope["nonce"]))
        ciphertext = base64.b64decode(str(envelope["ciphertext"]))
        return AESGCM(key).decrypt(nonce, ciphertext, b"horcrux-shard-cache")

    def _decode_legacy_shard_cache(self, cache_bytes: bytes) -> bytes:
        mask = (self.hardware_base * (len(cache_bytes) // 32 + 1))[: len(cache_bytes)]
        return bytes(a ^ b for a, b in zip(cache_bytes, mask, strict=True))

    # --- Shard 2: Legacy Migration (Async) ---
    async def _save_zshrc(self, x, shard):
        logger.info("Migrating Shard 2 to secure Keychain storage.")
        await self._save_keychain(x, shard, service="AuraHorcrux_2")

    async def _load_zshrc(self):
        x, s = await self._load_keychain(service="AuraHorcrux_2")
        if x:
            return x, s
        
        # Fallback to legacy .zshrc if necessary (XOR'd during transition)
        return await asyncio.to_thread(self._load_legacy_env)

    def _load_legacy_env(self):
        try:
            val = os.environ.get("AURA_HORCRUX")
            if val:
                return self._unpack(base64.b64decode(val))
            zshrc = os.path.expanduser("~/.zshrc")
            if os.path.exists(zshrc):
                with open(zshrc) as f:
                    for line in f:
                        if line.startswith("export AURA_HORCRUX="):
                            parts = line.split("=", 1)
                            if len(parts) > 1:
                                b64 = parts[1].strip().strip("'").strip('"')
                                return self._unpack(base64.b64decode(b64))
        except _HORCRUX_RECOVERABLE_ERRORS as exc:
            record_degradation("horcrux", exc)
            logger.debug("Legacy shard load failed: %s", exc)
        return None, None

    # --- Shard 3: ~/.aura/.core_seed (Async) ---
    async def _save_file(self, x, shard):
        await asyncio.to_thread(self._save_file_sync, x, shard)

    def _save_file_sync(self, x, shard):
        b64 = base64.b64encode(self._pack(x, shard)).decode()
        _write_private(Path(self.aura_dir) / ".core_seed", b64)

    async def _load_file(self):
        return await asyncio.to_thread(self._load_file_sync)

    def _load_file_sync(self):
        path = Path(self.aura_dir) / ".core_seed"
        if not path.exists():
            # A shard that has not been written yet is a first boot, not a
            # fault. Recorded as one, every fresh state root opened a
            # degradation and a resilience incident before anything had gone
            # wrong — the same shape as a continuity record that does not exist
            # yet being reported as a failure to read one.
            logger.debug("No file shard yet at %s; this is a first boot.", path)
            return None, None
        try:
            return self._unpack(base64.b64decode(path.read_text().strip()))
        except _HORCRUX_RECOVERABLE_ERRORS as exc:
            record_degradation("horcrux", exc)
            logger.debug("File shard load failed: %s", exc)
            return None, None

    # --- Dead Man's Recovery (Async) ---
    async def _load_hint(self, response):
        return await asyncio.to_thread(self._load_hint_sync, response)

    def _load_hint_sync(self, response):
        hint = Path(self.aura_dir) / ".hint_seed"
        if not hint.exists():
            # Same as the shard above: nothing written yet is a first boot.
            logger.debug("No hint shard yet at %s; this is a first boot.", hint)
            return None, None
        try:
            enc = base64.b64decode(hint.read_text().strip())
            h = hashlib.sha256(response.encode()).digest()
            mask = (h * (len(enc)//32 + 1))[:len(enc)]
            dec = bytes(a ^ b for a, b in zip(enc, mask, strict=True))
            return self._unpack(dec)
        except _HORCRUX_RECOVERABLE_ERRORS as exc:
            record_degradation("horcrux", exc)
            logger.debug("Hint shard load failed: %s", exc)
            return None, None

    # --- Core Logic (ZENITH: ASYNC) ---
    async def initialize(
        self, recovery_phrase=None, hint_answer=None, *,
        allow_provision: bool = True,
        admit_key: Callable[[bytes], Awaitable[bool]] | None = None,
        verify_only: bool = False,
    ) -> bool:
        """Harvest shards using async non-blocking I/O. Fallback to cache if Keychain stalls."""
        verify_only = verify_only or self._read_only
        if verify_only and (allow_provision or admit_key is None):
            raise ValueError("snapshot verification needs an existing payload admission check")
        await asyncio.to_thread(self._find_seed)
        tasks = [
            self._load_keychain(),
            self._load_zshrc(),
            self._load_file()
        ]
        results = await asyncio.gather(*tasks)
        
        primary_shards = {}
        for x, s in results:
            if x:
                primary_shards[x] = s
        raw_shards = dict(primary_shards)
        
        if hint_answer:
            x4, s4 = await self._load_hint(hint_answer)
            if x4:
                raw_shards[x4] = s4
            
        if recovery_phrase:
            x5, s5 = self._load_mnemonic(recovery_phrase)
            if x5:
                raw_shards[x5] = s5

        # --- CACHE FALLBACK ---
        cached = None
        if len(raw_shards) < self.threshold:
            logger.warning("Keychain/File harvest insufficient (%d/%d). Checking Shard Cache...", 
                           len(raw_shards), self.threshold)
            cached = self._load_shard_cache()
            for k, v in cached.items():
                if k not in raw_shards:
                    raw_shards[k] = v

        # Consistency verification
        shards: dict[int, bytes] = {}
        if raw_shards:
            lengths: dict[int, list[int]] = {}
            for sid, data in raw_shards.items():
                if 1 <= sid <= self.num_shares and data:
                    shard_len = len(data)
                    lengths.setdefault(shard_len, []).append(sid)
            if lengths:
                best_len = max(lengths.keys(), key=lambda k: len(lengths[k]))
                for sid in lengths[best_len]:
                    shards[sid] = raw_shards[sid]

        if len(shards) >= self.threshold:
            result = await self._recover_basis(shards, admit_key, cached)
            if result is None:
                logger.error("Horcrux recovery found no admissible threshold basis; key custody is unchanged.")
                return False
            if verify_only:
                return True
            basis, self.derived_key = result
            logger.info("✓ Master Key reconstructed (%d shards).", len(shards))
            # Background healing and cache update
            await self.heal(basis, primary_shards)
            self._save_shard_cache({index: _share_at(basis, index) for index in shards.keys() | basis.keys()})
            await asyncio.to_thread(self._keep_seed)
            return True

        if verify_only:
            return False
        # DEV mode fallback
        from core.config import Environment, config
        if config.env == Environment.DEV and shards:
            logger.warning("[DEV MODE] Recovering from %d shards.", len(shards))
            master_key = reconstruct_secret(shards)
            candidate = hashlib.sha256(master_key + self.hardware_base).digest()
            if admit_key is not None and not await admit_key(candidate):
                return False
            self.derived_key = candidate
            return True

        if not shards and allow_provision and admit_key is None:
            logger.warning("No shards found. Initializing new Horcrux.")
            mnemonic = await self.shatter_new(hint_answer)
            print(f"\n[SECURITY] RECOVERY PHRASE: {mnemonic}\n")
            return True

        logger.error("Critical: Insufficient shards (%d). System locked.", len(shards))
        return False

    async def _recover_basis(
        self, shares: dict[int, bytes], admit_key: Callable[[bytes], Awaitable[bool]] | None,
        cached: dict[int, bytes] | None,
    ) -> tuple[dict[int, bytes], bytes] | None:
        first = dict(list(shares.items())[:self.threshold])
        candidate = hashlib.sha256(reconstruct_secret(first) + self.hardware_base).digest()
        if admit_key is None:
            if all(_share_at(first, index) == value for index, value in shares.items() if index not in first):
                return first, candidate
            return None
        if await admit_key(candidate):
            return first, candidate
        # Nothing sealed here showed which seed it was, so the payload is asked of each.
        checked = {candidate}
        seeds = (self.hardware_base,) if self._base_is_shown else await asyncio.to_thread(self._seeds)
        for seed in seeds[1:]:
            candidate = hashlib.sha256(reconstruct_secret(first) + seed).digest()
            checked.add(candidate)
            if await admit_key(candidate):
                self._take_seed(seed)
                return first, candidate

        # Only an authenticated retained artifact can resolve conflicting
        # shares. A primary and its cached value are alternatives at one
        # coordinate, never independent votes toward the threshold.
        alternates = self._load_shard_cache() if cached is None else cached
        alternates = {index: shard for index, shard in alternates.items() if 1 <= index <= self.num_shares and shard}
        for basis in _recovery_bases(shares, alternates, self.threshold):
            secret = reconstruct_secret(basis)
            for seed in seeds:
                candidate = hashlib.sha256(secret + seed).digest()
                if candidate in checked:
                    continue
                checked.add(candidate)
                if await admit_key(candidate):
                    self._take_seed(seed)
                    return basis, candidate
        return None

    async def shatter_new(self, hint_answer=None):
        if not hint_answer:
             hint_answer = f"aura-default-{int(time.time())}"
        master_key = secrets.token_bytes(32)
        self.derived_key = hashlib.sha256(master_key + self.hardware_base).digest()
        shares = split_secret(master_key, self.threshold, self.num_shares)
        
        await asyncio.gather(
            self._save_keychain(1, shares[1]),
            self._save_zshrc(2, shares[2]),
            self._save_file(3, shares[3])
        )
        self._save_shard_cache({1: shares[1], 2: shares[2], 3: shares[3]})
        await asyncio.to_thread(self._keep_seed)

        # Sync parts remain sync.
        self._save_hint_sync(shares[4], hint_answer)
        
        return self._generate_mnemonic(5, shares[5])

    async def heal(self, basis: dict[int, bytes], current_shards: dict[int, bytes]) -> None:
        """Restore coordinates on the polynomial the retained shares already use."""
        if len(basis) != self.threshold:
            raise ValueError("healing requires an established threshold basis")
        tasks = []
        for position, save in ((1, self._save_keychain), (2, self._save_zshrc), (3, self._save_file)):
            shard = _share_at(basis, position)
            if current_shards.get(position) != shard:
                tasks.append(save(position, shard))
        if tasks:
            await asyncio.gather(*tasks)

    def _save_hint_sync(self, shard, response):
        """Helper for shatter_new."""
        h = hashlib.sha256(response.encode()).digest()
        packed = self._pack(4, shard) # Fixed index
        mask = (h * (len(packed)//32 + 1))[:len(packed)]
        enc = bytearray(a ^ b for a, b in zip(packed, mask, strict=True))
        _write_private(Path(self.aura_dir) / ".hint_seed", base64.b64encode(enc).decode())

    def _generate_mnemonic(self, x, shard):
        packed = self._pack(x, shard)
        return packed.hex()
        
    def _load_mnemonic(self, hex_str):
        try:
            packed = bytes.fromhex(hex_str.strip())
            return self._unpack(packed)
        except _HORCRUX_RECOVERABLE_ERRORS as exc:
            record_degradation("horcrux", exc)
            logger.debug("Mnemonic shard load failed: %s", exc)
            return None, None

    async def check_shards(self) -> dict[int, bool]:
        """Report only the shard locations this process can observe."""
        status = {}
        x1, _ = await self._load_keychain()
        status[1] = x1 is not None
        x2, _ = await self._load_keychain(service="AuraHorcrux_2")
        status[2] = x2 is not None
        x3, _ = await self._load_file()
        status[3] = x3 is not None
        status[4] = await asyncio.to_thread(
            os.path.exists,
            os.path.join(self.aura_dir, ".hint_seed"),
        )
        return status

    def get_key_string(self) -> str:
        if not self.derived_key:
            raise RuntimeError("Horcrux not initialized")
        return base64.b64encode(self.derived_key).decode()

    @property
    def key_identity_sha256(self) -> str:
        """Return a non-secret commitment to the active root-key identity."""

        if (
            not isinstance(self.derived_key, bytes)
            or len(self.derived_key) != 32
        ):
            raise RuntimeError("Horcrux not initialized")
        return hashlib.sha256(
            _KEY_IDENTITY_DOMAIN + self.derived_key
        ).hexdigest()

    def derive_subkey(self, context: str) -> bytes:
        """Derive one stable domain-separated key without exporting the root."""

        if not isinstance(context, str):
            raise ValueError("Horcrux subkey context is invalid")
        normalized = context.strip()
        if (
            normalized != context
            or normalized != normalized.lower()
            or _SUBKEY_CONTEXT_RE.fullmatch(normalized) is None
        ):
            raise ValueError("Horcrux subkey context is invalid")
        if (
            not isinstance(self.derived_key, bytes)
            or len(self.derived_key) != 32
        ):
            raise RuntimeError("Horcrux not initialized")
        return hmac.new(
            self.derived_key,
            _SUBKEY_DOMAIN + normalized.encode("ascii"),
            hashlib.sha256,
        ).digest()
