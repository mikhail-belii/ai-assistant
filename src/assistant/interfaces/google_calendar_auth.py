from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import os
import secrets
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
from dotenv import set_key
from pydantic import BaseModel, Field, SecretStr, ValidationError

from assistant.config import Settings
from assistant.core.models import generate_secret_key
from assistant.first_run import ensure_user_config
from assistant.google_calendar import (
    AUTH_URL,
    REVOKE_URL,
    SCOPES,
    CalendarCredentials,
    CalendarError,
    calendar_token_file,
    request_token,
)

PERSONAL_SETUP = "https://console.cloud.google.com/auth/overview/personal"
CALENDAR_API_SETUP = "https://console.cloud.google.com/apis/library/calendar-json.googleapis.com"
CONSENT_NOTICE = (
    "Ассистент сможет читать события основного календаря. Изменения требуют подтверждения.\n"
    "При запросе расписания названия и время встреч передаются выбранной модели. "
    "Если модель облачная, эти данные получает её провайдер. Ответы сохраняются в истории."
)


class _DesktopClient(BaseModel):
    client_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+\.apps\.googleusercontent\.com$")
    client_secret: SecretStr = Field(min_length=1)


class _ClientDownload(BaseModel):
    installed: _DesktopClient


def has_calendar_client(settings: Settings) -> bool:
    secret = settings.google_calendar_client_secret
    return bool(settings.google_calendar_client_id and secret and secret.get_secret_value())


def prepare_calendar_settings(settings: Settings, client_file: Path | None = None) -> Settings:
    updates: dict[str, str] = {}
    if client_file is not None:
        try:
            client = _ClientDownload.model_validate_json(
                client_file.expanduser().read_bytes()
            ).installed
        except (OSError, ValidationError) as exc:
            raise CalendarError(
                "Выберите скачанный у Google JSON клиента типа Desktop app."
            ) from exc
        updates["google_calendar_client_id"] = client.client_id
        updates["google_calendar_client_secret"] = client.client_secret.get_secret_value()
    key = settings.secret_key
    if key is None or not key.get_secret_value():
        if calendar_token_file(settings).is_file():
            raise CalendarError("Восстановите исходный ASSISTANT_SECRET_KEY для токена календаря.")
        updates["secret_key"] = generate_secret_key()
    prepared = settings.model_copy(
        update={
            name: SecretStr(value) if name != "google_calendar_client_id" else value
            for name, value in updates.items()
        }
    )
    CalendarCredentials.from_settings(prepared)
    if updates:
        env_path = settings.resolved_env_file()
        _save_settings(env_path, updates)
        prepared.env_file_path = env_path
    return prepared


def _save_settings(env_path: Path, updates: dict[str, str]) -> None:
    if env_path.is_symlink():
        raise CalendarError("Для автоматической настройки нужен обычный файл .env.")
    env = {name.upper(): value for name, value in os.environ.items()}
    values = {f"ASSISTANT_{name.upper()}": value for name, value in updates.items()}
    if any(name in env and env[name] != value for name, value in values.items()):
        raise CalendarError("Параметры календаря переопределены переменными среды запуска.")
    original = env_path.read_bytes() if env_path.exists() else b""
    temporary = NamedTemporaryFile(dir=env_path.parent, prefix=".env.calendar.", delete=False)
    staged = Path(temporary.name)
    try:
        with temporary:
            temporary.write(original)
        for name, value in values.items():
            set_key(staged, name, value, encoding="utf-8")
        staged.replace(env_path)
    finally:
        staged.unlink(missing_ok=True)


def _receive_code(client_id: str, verifier: str) -> tuple[str, str]:
    state = secrets.token_urlsafe(32)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=")
    code: str | None = None
    denied = False

    class Callback(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(5)

        def do_GET(self) -> None:
            nonlocal code, denied
            url = urlsplit(self.path)
            params = parse_qs(url.query)
            states = params.get("state", [])
            if (
                url.path != "/callback"
                or len(states) != 1
                or not secrets.compare_digest(states[0].encode(), state.encode())
            ):
                self.send_error(400)
                return
            codes = params.get("code", [])
            denied = "error" in params or len(codes) != 1
            if not denied:
                code = codes[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write("Вернитесь в консоль ассистента.".encode())

        def log_message(self, format: str, *args: object) -> None:
            # Callback URLs contain an authorization code.
            pass

    with HTTPServer(("127.0.0.1", 0), Callback) as server:
        server.timeout = 1
        redirect_uri = f"http://127.0.0.1:{server.server_port}/callback"
        url = (
            AUTH_URL
            + "?"
            + urlencode(
                {
                    "client_id": client_id,
                    "redirect_uri": redirect_uri,
                    "response_type": "code",
                    "scope": " ".join(SCOPES),
                    "access_type": "offline",
                    "prompt": "consent select_account",
                    "state": state,
                    "code_challenge": challenge.decode(),
                    "code_challenge_method": "S256",
                }
            )
        )
        if not webbrowser.open(url):
            print(f"Откройте ссылку для подключения Google Calendar\n{url}", flush=True)
        deadline = monotonic() + 180
        while code is None and not denied and monotonic() < deadline:
            server.handle_request()

    if denied:
        raise CalendarError("Google не получил согласие на подключение календаря.")
    if code is None:
        raise CalendarError(
            "Время подключения истекло. Если Google показал ошибку 403, добавьте выбранный "
            "аккаунт в Test users своего проекта Google Cloud и повторите /calendar connect."
        )
    return code, redirect_uri


async def authorize_calendar(credentials: CalendarCredentials) -> str:
    verifier = secrets.token_urlsafe(48)
    code, redirect_uri = await asyncio.to_thread(_receive_code, credentials.client_id, verifier)
    async with httpx.AsyncClient(timeout=15) as client:
        token = await request_token(
            client,
            credentials,
            grant_type="authorization_code",
            code=code,
            code_verifier=verifier,
            redirect_uri=redirect_uri,
        )
    if token.scope is not None and not set(SCOPES).issubset(token.scope.split()):
        raise CalendarError("Для подключения разрешите оба запрошенных доступа к календарю.")
    if token.refresh_token is None or not token.refresh_token.get_secret_value():
        raise CalendarError("Google не выдал разрешение для фонового доступа. Подключите заново.")
    return token.refresh_token.get_secret_value()


async def _connect(credentials: CalendarCredentials) -> None:
    print(CONSENT_NOTICE)
    consent = await asyncio.to_thread(input, "Подключить календарь? [да/нет] ")
    if consent.strip().lower() not in {"да", "д", "y", "yes"}:
        return
    credentials.save(await authorize_calendar(credentials))
    print("Google Calendar подключён. Запустите или перезапустите ассистента.")


async def revoke_calendar(credentials: CalendarCredentials) -> None:
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.post(REVOKE_URL, data={"token": credentials.load()})
    except httpx.RequestError as exc:
        raise CalendarError("Не удалось связаться с Google для отзыва доступа.") from exc
    if response.status_code not in {200, 400}:
        raise CalendarError("Google не подтвердил отзыв доступа. Попробуйте позже.")
    credentials.token_file.unlink(missing_ok=True)


async def _disconnect(credentials: CalendarCredentials) -> None:
    if not credentials.token_file.is_file():
        print("Google Calendar уже отключён.")
        return
    await revoke_calendar(credentials)
    print("Google Calendar отключён. Перезапустите ассистента.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Подключение личного Google Calendar")
    parser.add_argument("action", choices=("connect", "disconnect"))
    args = parser.parse_args()
    try:
        ensure_user_config(Settings.config_dir_path())
        credentials = CalendarCredentials.from_settings(Settings.load(Settings.discover_env_file()))
        asyncio.run(_connect(credentials) if args.action == "connect" else _disconnect(credentials))
    except (CalendarError, ValueError) as exc:
        sys.exit(str(exc))
    except (httpx.RequestError, OSError):
        sys.exit("Не удалось связаться с Google или сохранить настройки календаря.")
    except (KeyboardInterrupt, EOFError):
        sys.exit("Подключение прервано.")


if __name__ == "__main__":
    main()
