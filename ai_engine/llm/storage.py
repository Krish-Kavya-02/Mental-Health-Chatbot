"""Protected local storage for Sign in with ChatGPT credentials.

The storage layer deliberately has no FastAPI or OAuth knowledge.  It stores a
single JSON document through the operating-system keyring when one is
available, and otherwise uses an authenticated encrypted file.  Callers should
use :class:`CredentialStore` rather than writing token-shaped dictionaries
directly; the latter keeps the on-disk format private and makes redaction
straightforward.

The fallback cipher is a small standard-library authenticated stream-cipher
construction.  When ``cryptography`` is installed, AES-GCM is preferred.  The
fallback is intended for environments where installing optional dependencies
is not possible; the file is still owner-only (``0600``) and authenticated.
"""

from __future__ import annotations

import base64
import copy
import getpass
import hashlib
import hmac
import json
import os
import platform
import secrets
import stat
import tempfile
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional, Protocol


SENSITIVE_FIELD_NAMES = frozenset(
    {
        "access_token",
        "refresh_token",
        "id_token",
        "client_secret",
        "code_verifier",
        "authorization_code",
        "token",
        "password",
        "secret",
    }
)


class StorageError(RuntimeError):
    """Raised when protected credential storage cannot be read or written."""


def _is_sensitive_key(key: object) -> bool:
    if not isinstance(key, str):
        return False
    normalized = key.strip().lower().replace("-", "_")
    if normalized in SENSITIVE_FIELD_NAMES:
        return True
    return normalized.endswith("_token") or normalized.endswith("_secret")


def redact_secrets(value: Any, *, replacement: str = "[REDACTED]") -> Any:
    """Return a deep, JSON-like copy with secret fields redacted.

    This helper is safe to use in diagnostics and test assertions.  It never
    mutates the input object.  ``redact_for_log`` below additionally removes
    sensitive keys entirely, which is useful for structured logging.
    """

    if isinstance(value, Mapping):
        return {
            key: replacement if _is_sensitive_key(key) else redact_secrets(item, replacement=replacement)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_secrets(item, replacement=replacement) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(item, replacement=replacement) for item in value)
    return copy.deepcopy(value)


def redact_for_log(value: Any) -> Any:
    """Return a deep copy with secret fields omitted completely."""

    if isinstance(value, Mapping):
        return {
            key: redact_for_log(item)
            for key, item in value.items()
            if not _is_sensitive_key(key)
        }
    if isinstance(value, list):
        return [redact_for_log(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_for_log(item) for item in value)
    return copy.deepcopy(value)


def public_record(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the non-secret portion of a stored account record.

    ``CredentialStore`` records contain OAuth tokens for internal use.  This
    function is the one place used by the HTTP layer to construct responses,
    so token fields cannot accidentally leak through a status response.
    """

    if not record:
        return {}
    allowed = (
        "client_id",
        "issuer",
        "subject",
        "email",
        "name",
        "scopes",
        "expires_at",
        "earliest_refresh_at",
        "saved_at",
        "plan_access",
    )
    result: dict[str, Any] = {}
    for key in allowed:
        if key in record and not _is_sensitive_key(key):
            result[key] = copy.deepcopy(record[key])
    return result


class DocumentBackend(Protocol):
    """Minimal backend contract used by :class:`CredentialStore`."""

    def load(self) -> dict[str, Any]:
        ...

    def save(self, document: Mapping[str, Any]) -> None:
        ...

    def clear(self) -> None:
        ...


class InMemoryBackend:
    """Small backend useful for tests and embedded applications."""

    def __init__(self, initial: Optional[Mapping[str, Any]] = None) -> None:
        self._document = copy.deepcopy(dict(initial or {}))

    def load(self) -> dict[str, Any]:
        return copy.deepcopy(self._document)

    def save(self, document: Mapping[str, Any]) -> None:
        self._document = copy.deepcopy(dict(document))

    def clear(self) -> None:
        self._document = {}


class KeyringBackend:
    """Keyring-backed JSON document.

    ``keyring_module`` is injectable so callers and tests can supply a small
    fake implementing ``get_password``, ``set_password`` and
    ``delete_password``.  A missing or unusable keyring is reported through
    ``available`` and is handled by :class:`CredentialStore`.
    """

    def __init__(
        self,
        *,
        service: str = "mindmate.sign-in-with-chatgpt",
        username: str = "default",
        keyring_module: Any = None,
    ) -> None:
        if keyring_module is None:
            try:
                import keyring as keyring_module  # type: ignore[import-not-found]
            except Exception:
                keyring_module = None
        self.service = service
        self.username = username
        self.keyring = keyring_module

    @property
    def available(self) -> bool:
        return self.keyring is not None and all(
            callable(getattr(self.keyring, name, None))
            for name in ("get_password", "set_password", "delete_password")
        )

    def load(self) -> dict[str, Any]:
        if not self.available:
            raise StorageError("OS keyring is unavailable")
        try:
            encoded = self.keyring.get_password(self.service, self.username)
        except Exception as exc:  # pragma: no cover - backend-specific
            raise StorageError("OS keyring read failed") from exc
        if not encoded:
            return {}
        try:
            value = json.loads(encoded)
        except (TypeError, ValueError) as exc:
            raise StorageError("OS keyring contained invalid credential data") from exc
        if not isinstance(value, dict):
            raise StorageError("OS keyring contained an invalid document")
        return value

    def save(self, document: Mapping[str, Any]) -> None:
        if not self.available:
            raise StorageError("OS keyring is unavailable")
        try:
            # Compact JSON avoids logging-friendly pretty output in keyring
            # diagnostics while retaining a normal JSON document.
            encoded = json.dumps(document, separators=(",", ":"), sort_keys=True)
            self.keyring.set_password(self.service, self.username, encoded)
        except Exception as exc:  # pragma: no cover - backend-specific
            raise StorageError("OS keyring write failed") from exc

    def clear(self) -> None:
        if not self.available:
            raise StorageError("OS keyring is unavailable")
        try:
            self.keyring.delete_password(self.service, self.username)
        except Exception as exc:  # pragma: no cover - backend-specific
            # Keyring implementations disagree on the exception for a missing
            # item.  Clearing an already-empty backend is idempotent.
            if "not found" not in str(exc).lower() and "does not exist" not in str(exc).lower():
                raise StorageError("OS keyring delete failed") from exc


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _default_key_material(path: Path) -> bytes:
    configured = os.environ.get("CHATGPT_OAUTH_STORAGE_KEY")
    if configured:
        return configured.encode("utf-8")
    # The file remains owner-only.  A deterministic local binding lets a
    # process restart decrypt the fallback without writing an additional key
    # file beside the ciphertext.  Deployments needing a stronger boundary can
    # set CHATGPT_OAUTH_STORAGE_KEY or use the OS keyring.
    identity = "|".join(
        (
            "mindmate-chatgpt-oauth-v1",
            getpass.getuser(),
            platform.node(),
            str(path.expanduser().resolve()),
        )
    )
    return identity.encode("utf-8")


def _derive_key(secret: bytes, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", secret, salt, 200_000, 32)


def _xor_keystream(key: bytes, nonce: bytes, data: bytes) -> bytes:
    output = bytearray(len(data))
    offset = 0
    counter = 0
    while offset < len(data):
        block = hmac.new(key, nonce + counter.to_bytes(8, "big"), hashlib.sha256).digest()
        take = min(len(block), len(data) - offset)
        for index in range(take):
            output[offset + index] = data[offset + index] ^ block[index]
        offset += take
        counter += 1
    return bytes(output)


def _encrypt_fallback(plaintext: bytes, secret: bytes) -> dict[str, Any]:
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    key = _derive_key(secret, salt)
    ciphertext = _xor_keystream(key, nonce, plaintext)
    tag = hmac.new(key, b"mindmate-oauth-v1" + nonce + ciphertext, hashlib.sha256).digest()
    return {
        "version": 1,
        "cipher": "hmac-sha256-stream",
        "salt": _b64encode(salt),
        "nonce": _b64encode(nonce),
        "ciphertext": _b64encode(ciphertext),
        "tag": _b64encode(tag),
    }


def _decrypt_fallback(envelope: Mapping[str, Any], secret: bytes) -> bytes:
    try:
        salt = _b64decode(str(envelope["salt"]))
        nonce = _b64decode(str(envelope["nonce"]))
        ciphertext = _b64decode(str(envelope["ciphertext"]))
        tag = _b64decode(str(envelope["tag"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise StorageError("credential file is malformed") from exc
    key = _derive_key(secret, salt)
    expected = hmac.new(key, b"mindmate-oauth-v1" + nonce + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(expected, tag):
        raise StorageError("credential file authentication failed")
    return _xor_keystream(key, nonce, ciphertext)


def _encrypt_aes_gcm(plaintext: bytes, secret: bytes) -> dict[str, Any] | None:
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # type: ignore[import-not-found]
    except Exception:
        return None
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(12)
    key = _derive_key(secret, salt)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, b"mindmate-oauth-v1")
    return {
        "version": 1,
        "cipher": "aes-256-gcm",
        "salt": _b64encode(salt),
        "nonce": _b64encode(nonce),
        "ciphertext": _b64encode(ciphertext),
    }


def _decrypt_aes_gcm(envelope: Mapping[str, Any], secret: bytes) -> bytes:
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # type: ignore[import-not-found]
        salt = _b64decode(str(envelope["salt"]))
        nonce = _b64decode(str(envelope["nonce"]))
        ciphertext = _b64decode(str(envelope["ciphertext"]))
    except Exception as exc:
        raise StorageError("credential file is malformed") from exc
    key = _derive_key(secret, salt)
    try:
        return AESGCM(key).decrypt(nonce, ciphertext, b"mindmate-oauth-v1")
    except Exception as exc:
        raise StorageError("credential file authentication failed") from exc


class EncryptedFileBackend:
    """Owner-only encrypted JSON document backend."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        key_material: bytes | str | None = None,
        key: bytes | str | None = None,
    ) -> None:
        self.path = Path(path).expanduser()
        if key_material is None:
            key_material = key
        self._secret = (
            key_material.encode("utf-8")
            if isinstance(key_material, str)
            else bytes(key_material)
            if key_material is not None
            else _default_key_material(self.path)
        )

    def _ensure_parent(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            os.chmod(self.path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
        try:
            raw = self.path.read_text(encoding="utf-8")
            envelope = json.loads(raw)
        except (OSError, UnicodeError, ValueError) as exc:
            raise StorageError("credential file could not be read") from exc
        if not isinstance(envelope, Mapping) or envelope.get("version") != 1:
            raise StorageError("credential file has an unsupported format")
        cipher = envelope.get("cipher")
        if cipher == "aes-256-gcm":
            plaintext = _decrypt_aes_gcm(envelope, self._secret)
        elif cipher == "hmac-sha256-stream":
            plaintext = _decrypt_fallback(envelope, self._secret)
        else:
            raise StorageError("credential file has an unsupported cipher")
        try:
            document = json.loads(plaintext.decode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            raise StorageError("credential file contained invalid JSON") from exc
        if not isinstance(document, dict):
            raise StorageError("credential file contained an invalid document")
        return document

    def save(self, document: Mapping[str, Any]) -> None:
        self._ensure_parent()
        plaintext = json.dumps(document, separators=(",", ":"), sort_keys=True).encode("utf-8")
        envelope = _encrypt_aes_gcm(plaintext, self._secret) or _encrypt_fallback(plaintext, self._secret)
        encoded = json.dumps(envelope, separators=(",", ":"), sort_keys=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(temporary_path, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
            os.replace(temporary_path, self.path)
            try:
                os.chmod(self.path, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
        except OSError as exc:
            raise StorageError("credential file could not be written") from exc
        finally:
            if temporary_path is not None and temporary_path.exists():
                try:
                    temporary_path.unlink()
                except OSError:
                    pass

    def clear(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError as exc:
            raise StorageError("credential file could not be removed") from exc


class CredentialStore:
    """Store host identity, account registrations, and protected tokens.

    ``backend`` may be any :class:`DocumentBackend`.  If omitted, the store
    tries the OS keyring and falls back to an encrypted file.  Tokens never
    leave this class through a public-record helper; OAuth code accesses the
    internal record only when it needs to make an upstream request.
    """

    def __init__(
        self,
        backend: DocumentBackend | None = None,
        file_path: str | os.PathLike[str] | None = None,
        keyring_backend: KeyringBackend | None = None,
        key_material: bytes | str | None = None,
    ) -> None:
        self._fallback_backend: DocumentBackend | None = None
        if backend is not None and isinstance(backend, (str, os.PathLike)):
            # Permit the convenient ``CredentialStore(path)`` form without
            # weakening the backend protocol for real injected backends.
            file_path = backend
            backend = None
        if backend is not None:
            self.backend: DocumentBackend = backend
            self.backend_name = type(backend).__name__
        elif file_path is not None:
            # An explicit path is useful for tests, portable deployments, and
            # administrators who have selected a storage location; honor it
            # even when a keyring package happens to be installed.
            self.backend = EncryptedFileBackend(file_path, key_material=key_material)
            self.backend_name = "encrypted_file"
        else:
            keyring_candidate = keyring_backend or KeyringBackend()
            if keyring_candidate.available:
                self.backend = keyring_candidate
                self.backend_name = "keyring"
                default_path = os.environ.get(
                    "CHATGPT_OAUTH_STORAGE_PATH",
                    str(Path.home() / ".config" / "mindmate" / "chatgpt-oauth.json"),
                )
                self._fallback_backend = EncryptedFileBackend(default_path, key_material=key_material)
            else:
                default_path = os.environ.get(
                    "CHATGPT_OAUTH_STORAGE_PATH",
                    str(Path.home() / ".config" / "mindmate" / "chatgpt-oauth.json"),
                )
                self.backend = EncryptedFileBackend(default_path, key_material=key_material)
                self.backend_name = "encrypted_file"

    def _use_fallback(self) -> None:
        if self._fallback_backend is not None:
            self.backend = self._fallback_backend
            self.backend_name = "encrypted_file"
            self._fallback_backend = None

    def _load(self) -> dict[str, Any]:
        try:
            document = self.backend.load()
        except StorageError:
            if self._fallback_backend is None:
                raise
            self._use_fallback()
            document = self.backend.load()
        # A keyring can allow reads but reject writes (observed on Windows).
        # The signing-in process then switches to the encrypted fallback. A
        # new process must not interpret the still-empty keyring as a logout.
        # Only consult the fallback if the keyring has never stored accounts
        # or provider secrets; a token-cleared registration is a deliberate
        # logout and must never resurrect an older fallback credential.
        if (
            isinstance(document, dict)
            and self._fallback_backend is not None
            and not document.get("registrations")
            and not document.get("active_client_id")
            and not document.get("provider_secrets")
        ):
            fallback = self._fallback_backend.load()
            if isinstance(fallback, dict) and (fallback.get("registrations") or fallback.get("provider_secrets")):
                self._use_fallback()
                document = fallback
        if not isinstance(document, dict):
            raise StorageError("credential backend returned an invalid document")
        document.setdefault("version", 1)
        document.setdefault("registrations", {})
        if not isinstance(document["registrations"], dict):
            document["registrations"] = {}
        return document

    def _save(self, document: MutableMapping[str, Any]) -> None:
        try:
            self.backend.save(document)
        except StorageError:
            if self._fallback_backend is None:
                raise
            self._use_fallback()
            self.backend.save(document)

    def get_host_id(self) -> str | None:
        value = self._load().get("host_id")
        return value if isinstance(value, str) else None

    def set_host_id(self, host_id: str) -> None:
        document = self._load()
        document["host_id"] = host_id
        self._save(document)

    def get_active_client_id(self) -> str | None:
        value = self._load().get("active_client_id")
        return value if isinstance(value, str) else None

    def set_active_client_id(self, client_id: str | None) -> None:
        document = self._load()
        if client_id:
            document["active_client_id"] = client_id
        else:
            document.pop("active_client_id", None)
        self._save(document)

    def list_registrations(self) -> dict[str, dict[str, Any]]:
        registrations = self._load().get("registrations", {})
        return copy.deepcopy(registrations) if isinstance(registrations, dict) else {}

    def get_record(self, client_id: str | None = None) -> dict[str, Any] | None:
        document = self._load()
        selected = client_id or document.get("active_client_id")
        if not isinstance(selected, str) or not selected:
            return None
        record = document.get("registrations", {}).get(selected)
        return copy.deepcopy(record) if isinstance(record, dict) else None

    def save_record(self, client_id: str, record: Mapping[str, Any], *, activate: bool = True) -> None:
        document = self._load()
        registrations = document.setdefault("registrations", {})
        registrations[client_id] = copy.deepcopy(dict(record))
        if activate:
            document["active_client_id"] = client_id
        self._save(document)

    def update_record(self, client_id: str, **updates: Any) -> dict[str, Any]:
        record = self.get_record(client_id) or {"client_id": client_id}
        record.update(copy.deepcopy(updates))
        self.save_record(client_id, record, activate=False)
        return record

    def clear_tokens(self, client_id: str | None = None) -> dict[str, Any] | None:
        selected = client_id or self.get_active_client_id()
        if not selected:
            return None
        record = self.get_record(selected)
        if record is None:
            return None
        for key in (
            "access_token",
            "refresh_token",
            "id_token",
            "token_type",
            "expires_at",
            "earliest_refresh_at",
            "scopes",
            "plan_access",
        ):
            record.pop(key, None)
        record["scopes"] = []
        record["plan_access"] = False
        self.save_record(selected, record, activate=False)
        if self.get_active_client_id() == selected:
            self.set_active_client_id(None)
        return record

    def get_provider_secret(self, provider: str) -> str | None:
        """Read a provider API key without exposing the backend document."""

        name = str(provider or "").strip().lower()
        if not name:
            return None
        secrets_map = self._load().get("provider_secrets", {})
        if not isinstance(secrets_map, Mapping):
            return None
        value = secrets_map.get(name)
        return value if isinstance(value, str) and value else None

    def set_provider_secret(self, provider: str, value: str | None) -> None:
        """Store or remove a provider API key in protected backend storage."""

        name = str(provider or "").strip().lower()
        if not name:
            raise ValueError("provider is required")
        document = self._load()
        secrets_map = document.setdefault("provider_secrets", {})
        if not isinstance(secrets_map, dict):
            secrets_map = {}
            document["provider_secrets"] = secrets_map
        if value:
            secrets_map[name] = str(value)
        else:
            secrets_map.pop(name, None)
        self._save(document)

    def delete_provider_secret(self, provider: str) -> None:
        self.set_provider_secret(provider, None)

    def delete_record(self, client_id: str, *, keep_registration: bool = False) -> None:
        document = self._load()
        registrations = document.setdefault("registrations", {})
        if keep_registration and client_id in registrations:
            record = registrations[client_id]
            if isinstance(record, dict):
                for key in (
                    "access_token",
                    "refresh_token",
                    "id_token",
                    "token_type",
                    "expires_at",
                    "earliest_refresh_at",
                    "scopes",
                    "plan_access",
                ):
                    record.pop(key, None)
                record["scopes"] = []
                record["plan_access"] = False
        else:
            registrations.pop(client_id, None)
        if document.get("active_client_id") == client_id:
            document.pop("active_client_id", None)
        self._save(document)

    def clear_all(self) -> None:
        try:
            self.backend.clear()
        except StorageError:
            if self._fallback_backend is None:
                raise
            self._use_fallback()
            self.backend.clear()

    clear = clear_all

    def public_active_record(self) -> dict[str, Any]:
        return public_record(self.get_record())

    # Credential-oriented spellings keep the storage API discoverable for
    # small integrations without exposing the backend document itself.
    get_credentials = get_record
    save_credentials = save_record
    remove_credentials = delete_record
    get = get_record
    set = save_record


# Friendly aliases for callers that prefer an explicit credential-oriented
# name.  The aliases do not create a second storage format.
OAuthStorage = CredentialStore
TokenStore = CredentialStore
InMemoryCredentialStore = CredentialStore
EncryptedFileStore = EncryptedFileBackend
KeyringStore = KeyringBackend
EncryptedFileCredentialStore = EncryptedFileBackend
KeyringCredentialStore = KeyringBackend
FileSecretStore = EncryptedFileBackend


__all__ = [
    "CredentialStore",
    "DocumentBackend",
    "EncryptedFileBackend",
    "EncryptedFileCredentialStore",
    "EncryptedFileStore",
    "FileSecretStore",
    "InMemoryBackend",
    "InMemoryCredentialStore",
    "KeyringBackend",
    "KeyringCredentialStore",
    "KeyringStore",
    "OAuthStorage",
    "StorageError",
    "TokenStore",
    "public_record",
    "redact_for_log",
    "redact_secrets",
]
