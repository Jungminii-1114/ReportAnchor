"""Shared test isolation.

Tests must never read or change the developer's real Ollama Cloud key. When `keyring` is installed, the app's
CredentialVault talks to the OS credential vault (macOS Keychain, Windows Credential Manager), where a real key
saved through the app would override the test key and could be overwritten or deleted by a test. Every test
therefore starts with an empty in-memory keyring backend, restored afterwards. Tests that need a different
vault behaviour still patch CredentialVault or install their own backend on top of this one.

The backend is installed once per session, before any module-scoped app fixture starts (the app reads the vault at
startup), and emptied before every test.
"""
from __future__ import annotations

import pytest


@pytest.fixture(scope="session", autouse=True)
def isolated_keyring():
    try:
        import keyring
        from keyring.backend import KeyringBackend
    except ImportError:  # without keyring the vault is unavailable and the app falls back to OLLAMA_API_KEY
        yield None
        return

    class Memory(KeyringBackend):
        priority = 1  # keyring.core.recommended() accepts it, like a real OS vault

        def __init__(self):
            super().__init__()
            self.items = {}

        def get_password(self, service, username):
            return self.items.get((service, username))

        def set_password(self, service, username, password):
            self.items[(service, username)] = password

        def delete_password(self, service, username):
            del self.items[(service, username)]

    previous = keyring.get_keyring()
    memory = Memory()
    keyring.set_keyring(memory)
    try:
        yield memory
    finally:
        keyring.set_keyring(previous)


@pytest.fixture(autouse=True)
def empty_keyring(isolated_keyring):
    if isolated_keyring is not None:
        isolated_keyring.items.clear()
    yield isolated_keyring
