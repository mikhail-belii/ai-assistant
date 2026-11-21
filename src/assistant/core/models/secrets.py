from __future__ import annotations

from cryptography.fernet import Fernet, InvalidToken


class SecretKeyError(ValueError):
    pass


def generate_secret_key() -> str:
    return Fernet.generate_key().decode("ascii")


class SecretBox:
    def __init__(self, master_key: str) -> None:
        try:
            self._fernet = Fernet(master_key.encode("ascii"))
        except (ValueError, UnicodeEncodeError) as e:
            raise SecretKeyError(
                "ASSISTANT_SECRET_KEY имеет неверный формат. Сгенерируйте новый: "
                'uv run python -c "from assistant.core.models import generate_secret_key; '
                'print(generate_secret_key())"'
            ) from e

    def encrypt(self, secret: str) -> str:
        return self._fernet.encrypt(secret.encode("utf-8")).decode("ascii")

    def decrypt(self, token: str) -> str:
        try:
            return self._fernet.decrypt(token.encode("ascii")).decode("utf-8")
        except InvalidToken as e:
            raise SecretKeyError(
                "Не удалось расшифровать ключ провайдера: ASSISTANT_SECRET_KEY "
                "не совпадает с тем, которым ключ был зашифрован"
            ) from e
