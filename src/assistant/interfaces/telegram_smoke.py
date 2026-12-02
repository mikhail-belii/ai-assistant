from __future__ import annotations

import asyncio

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message

from assistant.config import Settings


async def run() -> None:
    settings = Settings.load(Settings.discover_env_file())
    token = settings.telegram_bot_token
    if token is None or not token.get_secret_value().strip():
        raise SystemExit("Укажи ASSISTANT_TELEGRAM_BOT_TOKEN в файле .env.")

    dispatcher = Dispatcher()

    @dispatcher.message(CommandStart(), F.chat.type == "private")
    async def start(message: Message) -> None:
        user = message.from_user
        if user is None:
            return
        if settings.telegram_owner_id is not None and user.id != settings.telegram_owner_id:
            return

        print(f"Telegram user ID: {user.id}", flush=True)
        await message.answer("Бот работает.")

    async with Bot(token=token.get_secret_value().strip()) as bot:
        identity = await bot.get_me()
        print(f"Открой https://t.me/{identity.username} и отправь /start.", flush=True)
        await dispatcher.start_polling(  # pyright: ignore[reportUnknownMemberType]
            bot, close_bot_session=False, allowed_updates=["message"]
        )


def main() -> None:
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
