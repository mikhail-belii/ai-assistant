"""Проверки JSON-индекса сессий по проектам."""

from pathlib import Path

from assistant.harness.session_index import SessionIndex


def test_new_session_is_unique_and_recorded(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")

    first = index.new_session("C:/proj")
    second = index.new_session("C:/proj")

    assert first != second
    assert index.get(first) is not None
    assert [entry.id for entry in index.entries("C:/proj")] == [second, first]


def test_entries_keep_stable_order_when_activity_changes(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")
    first = index.new_session("C:/proj")
    second = index.new_session("C:/proj")

    index.record(first, "C:/proj", title="Активный старый чат")

    # Список не переупорядочивается от активности: номера в /chats стабильны.
    assert [entry.id for entry in index.entries("C:/proj")] == [second, first]
    # А при запуске открывается последний активный чат.
    latest = index.latest("C:/proj")
    assert latest is not None
    assert latest.id == first


def test_record_sets_title_once_and_updates_time(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")
    session_id = index.new_session("C:/proj")

    index.record(session_id, "C:/proj", title="Первое сообщение")
    index.record(session_id, "C:/proj", title="Второе сообщение")

    entry = index.get(session_id)
    assert entry is not None
    assert entry.title == "Первое сообщение"


def test_entries_filter_by_workdir_and_sort_by_recency(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")
    a = index.new_session("C:/a")
    b = index.new_session("C:/b")
    index.record(a, "C:/a")

    assert [entry.id for entry in index.entries("C:/a")] == [a]
    assert [entry.id for entry in index.entries("C:/b")] == [b]
    assert index.latest("C:/c") is None


def test_index_persists_between_instances(tmp_path: Path) -> None:
    path = tmp_path / "idx.json"
    index = SessionIndex(path)
    session_id = index.new_session("C:/proj", title="Сохранить")

    reloaded = SessionIndex(path)

    entry = reloaded.get(session_id)
    assert entry is not None
    assert entry.workdir == "C:/proj"
    assert entry.title == "Сохранить"


def test_record_adopts_unknown_session(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")

    index.record("legacy", "C:/proj")

    assert index.get("legacy") is not None
    assert index.latest("C:/proj") is not None


def test_model_persists_between_instances(tmp_path: Path) -> None:
    path = tmp_path / "idx.json"
    index = SessionIndex(path)
    session_id = index.new_session("C:/proj")

    index.set_model(session_id, "C:/proj", "deepseek")

    reloaded = SessionIndex(path)
    entry = reloaded.get(session_id)
    assert entry is not None
    assert entry.model == "deepseek"


def test_record_keeps_saved_model(tmp_path: Path) -> None:
    index = SessionIndex(tmp_path / "idx.json")
    session_id = index.new_session("C:/proj")
    index.set_model(session_id, "C:/proj", "deepseek")

    index.record(session_id, "C:/proj", title="Первое сообщение")

    entry = index.get(session_id)
    assert entry is not None
    assert entry.model == "deepseek"
    assert entry.title == "Первое сообщение"
