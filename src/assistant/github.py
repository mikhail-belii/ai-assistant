from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Literal
from unicodedata import category

import httpx
from pydantic import BaseModel, Field, JsonValue, SecretStr, TypeAdapter, ValidationError

from assistant.core.contracts import ToolError
from assistant.github_mcp import (
    GitHubMcpClient,
    GitHubMcpNotFound,
    GitHubMcpSession,
    GitHubMcpUncertainWrite,
    McpArguments,
)
from assistant.github_mcp import (
    GitHubMcpError as GitHubError,
)
from assistant.github_repositories import GitHubRepositoryStore
from assistant.github_workflows import WORKFLOW_MESSAGE, WORKFLOW_PATH, WorkflowOptions
from assistant.integration_privacy import explicit_question
from assistant.observability.redaction import mask_secrets
from assistant.tools_builtin.filesystem import is_secret

type ItemKind = Literal["issues", "pulls"]
type ItemState = Literal["open", "closed", "all"]

_OWNER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,38}")
_REPOSITORY = re.compile(r"[a-zA-Z0-9_.-]{1,100}")
_RECENT_WRITES = 64
_MAX_BLOB_BYTES = 200_000
_TEXT_MODES = {"100644", "100755"}
_SHA = re.compile(r"[0-9a-f]{40}")
_SECRET = re.compile(
    r"(?i)\bGOCSPX-[a-z0-9_-]{8,}|"
    r"\b\d{8,14}:AA[A-Za-z0-9_-]{25,}|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"
)
_INTENT = re.compile(r"\b(?:github|гитхаб|pull\s+requests?|issues?|PR)\b", re.IGNORECASE)
_REPOSITORY_ACTION = re.compile(
    r"\b(?:покажи\w*|перечисли\w*|создай\w*|заведи\w*|открой\w*|прочитай\w*|"
    r"проверь\w*|найди\w*|закоммить|запушь|опубликуй|добавь|настрой\w*|"
    r"внеси|измени\w*|исправь|доработай|обнови|сделай|посмотри|разреши\w*|"
    r"список|статус\w*|какие|как прошли|что с)\b",
    re.IGNORECASE,
)

_CREATE_REPOSITORY = re.compile(
    r"создай\s+(?:(?:новый|закрытый|приватный|публичный)\s+){0,2}репозиторий\s+"
    r"(?:с именем\s+)?(?P<name>[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99})",
    re.IGNORECASE,
)

_GRANT_REPOSITORY = re.compile(
    rf"разреши\s+доступ\s+к\s+репозиторию\s+{_OWNER.pattern}/{_REPOSITORY.pattern}",
    re.IGNORECASE,
)


_USE_GITHUB_MCP = re.compile(
    r"\b(?:используй(?:те)?|воспользуйся|вызови(?:те)?|use)\s+"
    r"(?:(?:официальный|инструменты|интеграцию|сервер)\s+){0,3}"
    r"(?:mcp\s+github|github\s+mcp)\b",
    re.IGNORECASE,
)


def github_mcp_requested(text: str) -> bool:
    return not text.startswith("/") and _USE_GITHUB_MCP.search(text) is not None


def explicit_github_question(text: str) -> str | None:
    return explicit_question(text, "/github")


_REPOSITORY_MENTION = re.compile(
    rf"\bрепозитор\w*\s+{_OWNER.pattern}/{_REPOSITORY.pattern}", re.IGNORECASE
)
_GITHUB_FOLLOWUP = re.compile(r"\b(?:ветк\w*|коммит\w*|репозитор\w*|запуш\w*)\b", re.IGNORECASE)
_LOCAL_REPOSITORY = re.compile(
    r"\b(?:локально|локальн\w+|на (?:диске|компьютере)|в текущей папке)\b", re.IGNORECASE
)


def github_intent(
    text: str, *, repository_creation_enabled: bool = False, followup: bool = False
) -> bool:
    if text.startswith("/"):
        return False
    if _REPOSITORY_ACTION.search(text) and (
        _INTENT.search(text)
        or (
            not _LOCAL_REPOSITORY.search(text)
            and (_REPOSITORY_MENTION.search(text) or (followup and _GITHUB_FOLLOWUP.search(text)))
        )
    ):
        return True
    if _GRANT_REPOSITORY.fullmatch(text):
        return True
    return repository_creation_enabled and _CREATE_REPOSITORY.fullmatch(text) is not None


def owner_name(value: str) -> str:
    if not _OWNER.fullmatch(value) or contains_secret(value):
        raise ValueError("Укажите логин владельца GitHub.")
    return value


def repository_slug(value: str) -> str:
    if not _REPOSITORY.fullmatch(value) or value in {".", ".."} or contains_secret(value):
        raise ValueError("Укажите корректное имя репозитория GitHub.")
    return value


def repository_name(value: str) -> str:
    owner, separator, name = value.strip().partition("/")
    if not separator:
        raise ValueError("Укажите репозиторий в формате владелец/репозиторий.")
    return f"{owner_name(owner)}/{repository_slug(name)}"


def repository_description(value: str) -> str:
    if len(value) > 350 or contains_secret(value) or (value and not value.isprintable()):
        raise ValueError("Описание должно быть коротким текстом без секретов.")
    return value


def contains_secret(value: str) -> bool:
    return bool(_SECRET.search(value)) or value != mask_secrets(value)


def branch_name(value: str) -> str:
    if (
        not value
        or value in {"@", "HEAD"}
        or len(value) > 240
        or value.startswith("-")
        or value.endswith(".")
        or ".." in value
        or "@{" in value
        or contains_secret(value)
        or any(c.isspace() or category(c) in {"Cc", "Cf"} or c in "\\~^:?*[" for c in value)
        or any(
            not part or part.startswith(".") or part.endswith(".lock") for part in value.split("/")
        )
    ):
        raise ValueError("Укажите корректное имя ветки Git.")
    return value


def repository_path(value: str) -> str:
    parts = value.split("/")
    if (
        len(value) > 480
        or any(char in value for char in "\\:")
        or contains_secret(value)
        or any(category(c) in {"Cc", "Cf"} for c in value)
        or any(
            not part
            or part.endswith((".", " "))
            or part.casefold() == ".git"
            or re.fullmatch(r"git~[1-9][0-9]*", part, re.IGNORECASE)
            for part in parts
        )
    ):
        raise ValueError("Укажите путь относительно корня репозитория.")
    if any(is_secret(PurePosixPath(part)) for part in parts):
        raise ValueError("Файлы и каталоги с секретами недоступны.")
    return value


def writable_path(value: str) -> str:
    path = repository_path(value)
    parts = path.casefold().split("/")
    if (
        parts[:2] in ([".github", "workflows"], [".github", "actions"])
        or parts == [".github"]
        or re.fullmatch(r"github~[1-9][0-9]*", parts[0])
    ):
        raise ValueError("Этот инструмент не изменяет конфигурацию автоматизаций GitHub.")
    return path


def _text(value: str, limit: int) -> str:
    if contains_secret(value):
        return "[Скрыто: похоже на секрет]"
    return "".join(
        char if char in "\n\t" or category(char) not in {"Cc", "Cf"} else " "
        for char in value[:limit]
    )


class _User(BaseModel):
    login: str


class _PullBranch(BaseModel):
    ref: str


class GitHubItem(BaseModel):
    number: int = Field(gt=0)
    title: str
    state: str
    body: str | None = None
    user: _User | None = None
    updated_at: str | None = None
    draft: bool | None = None
    merged: bool | None = None
    pull_request: dict[str, JsonValue] | None = None
    head: _PullBranch | None = None
    base: _PullBranch | None = None

    def summary(
        self, repository: str, kind: ItemKind, *, detail: bool = False
    ) -> dict[str, object]:
        section = "issues" if kind == "issues" else "pull"
        result: dict[str, object] = {
            "number": self.number,
            "title": _text(self.title, 240),
            "state": _text(self.state.lower(), 40),
            "author": _text(self.user.login, 80) if self.user else None,
            "updated_at": _text(self.updated_at, 40) if self.updated_at is not None else None,
            "url": f"https://github.com/{repository}/{section}/{self.number}",
        }
        if self.draft is not None:
            result["draft"] = self.draft
        if self.merged is not None:
            result["merged"] = self.merged
        if detail:
            result["body"] = _text(self.body or "", 3000)
            result["body_truncated"] = len(self.body or "") > 3000
        return result


class _WorkflowRun(BaseModel):
    id: int = Field(gt=0)
    name: str | None = None
    display_title: str = ""
    head_branch: str | None = None
    status: str
    conclusion: str | None = None
    created_at: str


class _WorkflowPage(BaseModel):
    total_count: int
    workflow_runs: list[_WorkflowRun]


class _GitObject(BaseModel):
    sha: str = Field(pattern=r"^[0-9a-f]{40}$")


class _Ref(BaseModel):
    ref: str
    object: _GitObject


class _TreeEntry(_GitObject):
    path: str
    type: str
    mode: str
    size: int | None = None


class _Tree(_GitObject):
    tree: list[_TreeEntry]
    truncated: bool = False


class _CursorPage(BaseModel):
    has_next_page: bool = Field(alias="hasNextPage")
    end_cursor: str | None = Field(default=None, alias="endCursor")


class _IssuePage(BaseModel):
    issues: list[GitHubItem]
    page_info: _CursorPage = Field(alias="pageInfo")


class _Repository(BaseModel):
    full_name: str
    default_branch: str
    private: bool
    visibility: str | None = None


class _RepositorySearch(BaseModel):
    items: list[_Repository]


class _WriteReceipt(BaseModel):
    url: str


_ITEM = TypeAdapter(GitHubItem)
_ITEMS = TypeAdapter(list[GitHubItem])
_ISSUE_PAGE = TypeAdapter(_IssuePage)
_RUNS = TypeAdapter(_WorkflowPage)
_REPOSITORY_SEARCH = TypeAdapter(_RepositorySearch)
_USER = TypeAdapter(_User)
_TREE = TypeAdapter(_Tree)
_REF = TypeAdapter(_Ref)
_GIT_OBJECT = TypeAdapter(_GitObject)
_WRITE_RECEIPT = TypeAdapter(_WriteReceipt)


def _target(repository: str) -> McpArguments:
    owner, _, repo = repository.partition("/")
    return {"owner": owner, "repo": repo}


class GitHubClient:
    def __init__(
        self,
        token: SecretStr,
        repositories: tuple[str, ...],
        *,
        write_enabled: bool = False,
        code_write_enabled: bool = False,
        repository_creation_owner: str | None = None,
        workflow_write_enabled: bool = False,
        repository_store: GitHubRepositoryStore | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not token.get_secret_value().startswith("github_pat_"):
            raise ValueError("Для интеграции нужен fine-grained токен GitHub.")
        names = [repository_name(name) for name in repositories]
        self._repositories = {name.casefold(): name for name in names}
        self.repository_creation_owner = (
            owner_name(repository_creation_owner) if repository_creation_owner is not None else None
        )
        self._repository_store = repository_store
        if (
            not self._repositories
            and self.repository_creation_owner is None
            and repository_store is None
        ):
            raise ValueError("Укажите разрешённые репозитории или владельца для создания.")
        self.write_enabled = write_enabled
        self.code_write_enabled = code_write_enabled
        self.workflow_write_enabled = workflow_write_enabled
        self._mcp = GitHubMcpClient(token, transport)
        self._write_lock = asyncio.Lock()
        self._writes: OrderedDict[tuple[str, str, str], dict[str, object] | None] = OrderedDict()

    @property
    def can_grant_repository_access(self) -> bool:
        return self._repository_store is not None

    @property
    def repositories(self) -> tuple[str, ...]:
        approved = dict(self._repositories)
        if self._repository_store is not None:
            for name in self._repository_store.repositories():
                approved.setdefault(name.casefold(), name)
        return tuple(approved.values())

    def resolve_repository(self, name: str) -> str:
        key = name.casefold()
        if repository := self._repositories.get(key):
            return repository
        if self._repository_store is not None:
            for repository in self._repository_store.repositories():
                if key == repository.casefold():
                    return repository
            raise GitHubError(
                "Репозиторий отсутствует в списке разрешённых. "
                "Запросите у владельца доступ к этому репозиторию."
            )
        raise GitHubError("Репозиторий отсутствует в списке разрешённых.")

    async def allow_repository(self, name: str) -> str:
        repository = repository_name(name)
        if configured := self._repositories.get(repository.casefold()):
            return configured
        if self._repository_store is None:
            raise GitHubError("Сохранение разрешений на репозитории GitHub недоступно.")
        return await asyncio.to_thread(self._repository_store.add, repository)

    async def list_items(
        self, repository: str, kind: ItemKind, state: ItemState, page: int
    ) -> tuple[list[dict[str, object]], int | None]:
        repository = self.resolve_repository(repository)
        params = _target(repository)
        params["perPage"] = 20
        params["fields"] = ["number", "title", "state", "user", "updated_at"]
        async with self._mcp.session() as mcp:
            if kind == "pulls":
                params.update(page=page, state=state)
                items = _decode(await mcp.call("list_pull_requests", params), _ITEMS)
                next_page = page + 1 if len(items) == 20 else None
            else:
                if state != "all":
                    params["state"] = state.upper()
                for current_page in range(1, page + 1):
                    result = _decode(await mcp.call("list_issues", params), _ISSUE_PAGE)
                    cursor = result.page_info.end_cursor if result.page_info.has_next_page else None
                    if current_page == page:
                        return [
                            item.summary(repository, kind) for item in result.issues
                        ], page + 1 if cursor else None
                    if not cursor or params.get("after") == cursor:
                        return [], None
                    params["after"] = cursor
                return [], None
        return [item.summary(repository, kind) for item in items], next_page

    @staticmethod
    async def _get_item(
        mcp: GitHubMcpSession, repository: str, kind: ItemKind, number: int
    ) -> GitHubItem:
        params = _target(repository)
        params["method"] = "get"
        if kind == "issues":
            params["issue_number"] = number
            data = await mcp.call("issue_read", params)
        else:
            params["pullNumber"] = number
            data = await mcp.call("pull_request_read", params)
        item = _decode(data, _ITEM)
        if item.number != number:
            raise GitHubError("GitHub MCP вернул запись с другим номером.")
        if kind == "issues" and item.pull_request is not None:
            raise GitHubError("Этот номер относится к pull request. Запросите его как PR.")
        return item

    async def get_item(self, repository: str, kind: ItemKind, number: int) -> dict[str, object]:
        repository = self.resolve_repository(repository)
        async with self._mcp.session() as mcp:
            item = await self._get_item(mcp, repository, kind, number)
        return item.summary(repository, kind, detail=True)

    async def list_runs(
        self, repository: str, page: int, branch: str | None
    ) -> tuple[list[dict[str, object]], int | None]:
        repository = self.resolve_repository(repository)
        params = _target(repository)
        params.update(method="list_workflow_runs", perPage=10, page=page)
        if branch is not None:
            params["workflow_runs_filter"] = {"branch": branch}
        async with self._mcp.session() as mcp:
            result = _decode(await mcp.call("actions_list", params), _RUNS)
        runs: list[dict[str, object]] = [
            {
                "name": _text(run.name or "", 120),
                "title": _text(run.display_title, 200),
                "branch": _text(run.head_branch, 240) if run.head_branch is not None else None,
                "status": _text(run.status, 40),
                "conclusion": _text(run.conclusion, 40) if run.conclusion is not None else None,
                "created_at": _text(run.created_at, 40),
                "url": f"https://github.com/{repository}/actions/runs/{run.id}",
            }
            for run in result.workflow_runs
        ]
        return runs, page + 1 if page * 10 < result.total_count else None

    @staticmethod
    async def _repository(mcp: GitHubMcpSession, repository: str) -> _Repository:
        result = _decode(
            await mcp.call(
                "search_repositories",
                {"query": f"repo:{repository}", "perPage": 1, "minimal_output": False},
            ),
            _REPOSITORY_SEARCH,
        )
        for item in result.items:
            if item.full_name.casefold() == repository.casefold():
                return item
        raise GitHubError("GitHub MCP не подтвердил точное имя репозитория.")

    @staticmethod
    async def _head(mcp: GitHubMcpSession, repository: str, branch: str) -> str:
        params = _target(repository)
        params.update(sha=f"refs/heads/{branch_name(branch)}", detail="none")
        return _decode(await mcp.call("get_commit", params), _GIT_OBJECT).sha

    @staticmethod
    async def _tree(mcp: GitHubMcpSession, repository: str, sha: str) -> _Tree:
        params = _target(repository)
        params.update(tree_sha=sha, recursive=False)
        tree = _decode(await mcp.call("get_repository_tree", params), _TREE)
        if tree.truncated:
            raise GitHubError("GitHub MCP вернул неполное дерево. Уточните путь к файлу.")
        return tree

    async def _entry(
        self,
        mcp: GitHubMcpSession,
        repository: str,
        sha: str,
        path: str,
        cache: dict[str, _Tree] | None = None,
        *,
        exact_spelling: bool = False,
    ) -> _TreeEntry | None:
        trees = cache if cache is not None else {}
        parts = path.split("/")
        for i, part in enumerate(parts):
            if sha not in trees:
                trees[sha] = await self._tree(mcp, repository, sha)
            matches = [node for node in trees[sha].tree if node.path.casefold() == part.casefold()]
            if not matches:
                return None
            if len(matches) != 1 or (exact_spelling and matches[0].path != part):
                raise GitHubError("Репозиторий уже содержит путь с похожим именем.")
            entry = matches[0]
            if i == len(parts) - 1:
                return entry if entry.path == part else None
            if entry.path != part or entry.type != "tree":
                raise GitHubError("Часть пути не является каталогом.")
            sha = entry.sha
        return None

    async def create_repository(
        self, owner: str, name: str, *, private: bool, description: str
    ) -> dict[str, object]:
        permitted = self.repository_creation_owner
        if permitted is None or owner.casefold() != permitted.casefold():
            raise GitHubError("Создание репозиториев для этого владельца отключено.")
        try:
            name = repository_slug(name)
            description = repository_description(description)
        except ValueError as exc:
            raise GitHubError(str(exc)) from exc

        repository = f"{permitted}/{name}"
        async with self._write_lock, self._mcp.session() as mcp:
            account = _decode(await mcp.call("get_me", {}), _USER)
            arguments: McpArguments = {
                "name": name,
                "private": private,
                "autoInit": True,
                "description": description,
            }
            if account.login.casefold() != permitted.casefold():
                arguments["organization"] = permitted
            data = await mcp.call("create_repository", arguments)
            try:
                created = _decode(data, _WRITE_RECEIPT)
                if created.url.casefold() != f"https://github.com/{repository}".casefold():
                    raise GitHubError("GitHub MCP вернул другую ссылку.")
                details = await self._repository(mcp, repository)
                if details.private is not private or details.visibility != (
                    "private" if private else "public"
                ):
                    raise GitHubError("GitHub MCP не подтвердил видимость репозитория.")
                default_branch = branch_name(details.default_branch)
            except (GitHubError, ValueError):
                raise GitHubMcpUncertainWrite(
                    "GitHub MCP не подтвердил владельца, основную ветку или видимость. "
                    f"Проверьте https://github.com/{repository} перед повтором."
                ) from None
            result: dict[str, object] = {
                "repository": repository,
                "private": private,
                "default_branch": default_branch,
                "allowed": repository.casefold() in self._repositories,
                "url": f"https://github.com/{repository}",
            }
            if self.can_grant_repository_access:
                try:
                    await self.allow_repository(repository)
                except ToolError as exc:
                    result["access_warning"] = str(exc)
                else:
                    result["allowed"] = True
            return result

    async def _snapshot(
        self, mcp: GitHubMcpSession, repository: str, branch: str | None
    ) -> tuple[str, str]:
        if branch is None:
            branch = (await self._repository(mcp, repository)).default_branch
        return branch, await self._head(mcp, repository, branch)

    async def list_files(
        self, repository: str, branch: str | None, path: str, offset: int
    ) -> dict[str, object]:
        repository = self.resolve_repository(repository)
        async with self._mcp.session() as mcp:
            branch, commit_sha = await self._snapshot(mcp, repository, branch)
            tree_sha = commit_sha
            if path:
                entry = await self._entry(mcp, repository, tree_sha, repository_path(path))
                if entry is None or entry.type != "tree":
                    raise GitHubError("Каталог не найден в этой ветке.")
                tree_sha = entry.sha
            tree = await self._tree(mcp, repository, tree_sha)
        entries = [
            {"name": entry.path, "type": entry.type}
            for entry in tree.tree
            if (entry.type == "tree" or (entry.type == "blob" and entry.mode in _TEXT_MODES))
            and _listable(entry.path)
        ]
        return {
            "repository": repository,
            "branch": branch,
            "commit_sha": commit_sha,
            "path": path,
            "entries": entries[offset : offset + 80],
            "next_offset": offset + 80 if offset + 80 < len(entries) else None,
        }

    async def read_file(
        self, repository: str, branch: str | None, path: str, start_line: int
    ) -> dict[str, object]:
        path = repository_path(path)
        repository = self.resolve_repository(repository)
        async with self._mcp.session() as mcp:
            branch, commit_sha = await self._snapshot(mcp, repository, branch)
            entry = await self._entry(mcp, repository, commit_sha, path)
            if entry is None or entry.mode not in _TEXT_MODES or entry.type != "blob":
                raise GitHubError("Укажите путь к обычному файлу. Ссылки и подмодули не читаются.")
            if entry.size is not None and entry.size > _MAX_BLOB_BYTES:
                raise GitHubError("Этот файл слишком большой для чтения.")
            params = _target(repository)
            params.update(path=path, sha=commit_sha)
            content = await mcp.read_file(params, entry.sha)
        raw = content.encode("utf-8")
        if len(raw) > _MAX_BLOB_BYTES:
            raise GitHubError("Этот файл слишком большой для чтения.")
        blob = f"blob {len(raw)}\0".encode() + raw
        if hashlib.sha1(blob, usedforsecurity=False).hexdigest() != entry.sha:
            raise GitHubError("GitHub MCP вернул содержимое, не совпадающее с выбранной версией.")
        if "\0" in content or contains_secret(content):
            raise GitHubError("Файл содержит двоичные данные или значения, похожие на секреты.")
        lines = content.splitlines(keepends=True)
        selected = ""
        next_line = None
        for index in range(start_line - 1, min(len(lines), start_line + 119)):
            line = lines[index]
            if len(selected) + len(line) > 8000:
                if not selected:
                    raise GitHubError("Строка превышает лимит чтения файла.")
                next_line = index + 1
                break
            selected += line
        if next_line is None and len(lines) > start_line + 119:
            next_line = start_line + 120
        return {
            "path": path,
            "branch": branch,
            "commit_sha": commit_sha,
            "start_line": start_line,
            "content": _text(selected, 8000),
            "next_line": next_line,
        }

    async def publish_commit(
        self,
        repository: str,
        *,
        base: str,
        base_sha: str,
        branch: str,
        message: str,
        files: Mapping[str, str],
    ) -> dict[str, object]:
        if not self.code_write_enabled:
            raise GitHubError("Публикация коммитов отключена.")
        if len(message) > 240 or contains_secret(message) or len(files) > 8:
            raise GitHubError("Проверьте сообщение коммита и количество файлов.")
        if sum(len(content) for content in files.values()) > 16_000:
            raise GitHubError("Содержимое файлов превышает лимит одной публикации.")
        for path, content in files.items():
            writable_path(path)
            if "\0" in content or contains_secret(content):
                raise GitHubError("Замените похожие на секрет данные перед публикацией.")
        return await self._publish_new_branch(
            repository, base=base, base_sha=base_sha, branch=branch, message=message, files=files
        )

    async def publish_workflow(
        self,
        repository: str,
        *,
        base: str,
        base_sha: str,
        branch: str,
        workflow: WorkflowOptions,
    ) -> dict[str, object]:
        if not self.workflow_write_enabled:
            raise GitHubError("Публикация GitHub Actions отключена.")
        try:
            content = workflow.render(base)
        except ValueError as exc:
            raise GitHubError(str(exc)) from exc
        result = await self._publish_new_branch(
            repository,
            base=base,
            base_sha=base_sha,
            branch=branch,
            message=WORKFLOW_MESSAGE,
            files={WORKFLOW_PATH: content},
            workflow_only=True,
        )
        return {**result, "path": WORKFLOW_PATH}

    async def _publish_new_branch(
        self,
        repository: str,
        *,
        base: str,
        base_sha: str,
        branch: str,
        message: str,
        files: Mapping[str, str],
        workflow_only: bool = False,
    ) -> dict[str, object]:
        repository = self.resolve_repository(repository)
        base, branch = branch_name(base), branch_name(branch)
        if branch.casefold() == base.casefold() or not _SHA.fullmatch(base_sha) or not files:
            raise GitHubError("Укажите исходный коммит и отдельную новую ветку.")
        async with self._write_lock, self._mcp.session() as mcp:
            try:
                await self._head(mcp, repository, branch)
            except GitHubMcpNotFound:
                pass
            else:
                raise GitHubError("Ветка уже существует. Укажите имя новой ветки.")
            if workflow_only and (await self._repository(mcp, repository)).default_branch != base:
                raise GitHubError("Основная ветка изменилась. Подтвердите публикацию заново.")
            if await self._head(mcp, repository, base) != base_sha:
                raise GitHubError(
                    "Исходная ветка изменилась. Перечитайте файлы и подтвердите заново."
                )
            cache: dict[str, _Tree] = {}
            for path in files:
                old = await self._entry(mcp, repository, base_sha, path, cache, exact_spelling=True)
                if workflow_only and old is not None:
                    raise GitHubError("Файл CI уже существует. Он не будет перезаписан.")
                if old is not None and (old.type != "blob" or old.mode != "100644"):
                    raise GitHubError(
                        "GitHub MCP сохраняет файлы с обычным режимом 100644. "
                        "Публикация этого файла могла бы изменить его тип или режим."
                    )
            if await self._head(mcp, repository, base) != base_sha:
                raise GitHubError(
                    "Исходная ветка изменилась. Перечитайте файлы и подтвердите заново."
                )
            ref = f"refs/heads/{branch}"
            params = _target(repository)
            created = await mcp.call(
                "create_branch", params | {"branch": branch, "from_branch": base}
            )
            try:
                created_ref = _decode(created, _REF)
                if created_ref.ref != ref or created_ref.object.sha != base_sha:
                    raise GitHubError("Новая ветка указывает на другой исходный SHA.")
                if await self._head(mcp, repository, branch) != base_sha:
                    raise GitHubError("Новая ветка изменилась сразу после создания.")
            except GitHubError:
                raise GitHubMcpUncertainWrite(
                    f"GitHub MCP не подтвердил SHA созданной ветки {branch}. "
                    "Проверьте ветку в GitHub."
                ) from None

            changes: list[JsonValue] = [
                {"path": path, "content": content} for path, content in files.items()
            ]
            push = params.copy()
            push.update(branch=branch, message=message, files=changes)
            try:
                published = _decode(await mcp.call("push_files", push), _REF)
                commit_sha = published.object.sha
                if (
                    published.ref != ref
                    or commit_sha == base_sha
                    or await self._head(mcp, repository, branch) != commit_sha
                ):
                    raise GitHubError("GitHub MCP не подтвердил новый коммит в ожидаемой ветке.")
            except GitHubError as exc:
                raise GitHubMcpUncertainWrite(
                    f"Ветка {branch} создана. Проверьте результат публикации коммита: {exc}"
                ) from None
        return {
            "branch": branch,
            "commit_sha": commit_sha,
            "url": f"https://github.com/{repository}/commit/{commit_sha}",
        }

    async def create(
        self, task_id: str, repository: str, kind: ItemKind, body: dict[str, str | bool]
    ) -> dict[str, object]:
        if not self.write_enabled:
            raise GitHubError("Запись в GitHub отключена.")
        repository = self.resolve_repository(repository)
        payload = json.dumps(body, sort_keys=True, ensure_ascii=False).encode()
        key = (task_id, f"{repository}/{kind}", hashlib.sha256(payload).hexdigest())
        async with self._write_lock:
            if key in self._writes:
                existing = self._writes[key]
                if existing is None:
                    raise GitHubMcpUncertainWrite(
                        "Результат неизвестен. Проверьте записи в GitHub."
                    )
                return existing
            async with self._mcp.session() as mcp:
                self._writes[key] = None
                if len(self._writes) > _RECENT_WRITES:
                    self._writes.popitem(last=False)
                params = _target(repository)
                params.update(body)
                try:
                    if kind == "issues":
                        params["method"] = "create"
                        response = await mcp.call("issue_write", params)
                    else:
                        response = await mcp.call("create_pull_request", params)
                except GitHubMcpUncertainWrite:
                    raise
                except GitHubError:
                    self._writes.pop(key)
                    raise

                try:
                    receipt = _decode(response, _WRITE_RECEIPT)
                    section = "issues" if kind == "issues" else "pull"
                    prefix = re.escape(f"https://github.com/{repository}/{section}/")
                    found = re.fullmatch(prefix + r"([1-9][0-9]{0,9})", receipt.url, re.IGNORECASE)
                    if found is None:
                        raise GitHubError("GitHub MCP не подтвердил ссылку на запись.")
                    item = await self._get_item(mcp, repository, kind, int(found[1]))
                    if kind == "pulls" and (
                        item.draft is not body.get("draft")
                        or item.head is None
                        or item.head.ref != body.get("head")
                        or item.base is None
                        or item.base.ref != body.get("base")
                    ):
                        raise GitHubError(
                            "GitHub MCP не подтвердил тип pull request или его ветки."
                        )
                except GitHubError:
                    raise GitHubMcpUncertainWrite(
                        "GitHub MCP принял запись, но её параметры не удалось подтвердить. "
                        "Проверьте список GitHub перед повтором."
                    ) from None
                result = item.summary(repository, kind)
                self._writes[key] = result
                return result


def _listable(name: str) -> bool:
    try:
        return "/" not in name and repository_path(name) == name
    except ValueError:
        return False


def _decode[T](value: JsonValue, schema: TypeAdapter[T]) -> T:
    try:
        return schema.validate_python(value)
    except ValidationError:
        raise GitHubError("GitHub MCP вернул данные неожиданного формата.") from None
