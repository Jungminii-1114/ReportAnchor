"""Store the Ollama Cloud credential in the operating system's credential vault."""

SERVICE = "ReportAnchor"
ACCOUNT = "ollama-cloud"


class CredentialError(Exception):
    pass


class CredentialVault:
    @staticmethod
    def _backend():
        import keyring
        from keyring.core import recommended

        backend = keyring.get_keyring()
        if not recommended(backend):
            raise RuntimeError("No supported credential vault")
        return backend

    def read(self) -> str | None:
        try:
            return self._backend().get_password(SERVICE, ACCOUNT)
        except Exception:
            raise CredentialError("운영체제의 자격 증명 저장소를 열 수 없어요.") from None

    def update(self, value: str | None) -> None:
        try:
            backend = self._backend()
            if value is not None:
                backend.set_password(SERVICE, ACCOUNT, value)
            elif backend.get_password(SERVICE, ACCOUNT) is not None:
                backend.delete_password(SERVICE, ACCOUNT)
        except Exception:
            raise CredentialError("운영체제의 자격 증명 저장소에 변경을 저장할 수 없어요.") from None
