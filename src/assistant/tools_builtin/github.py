from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from assistant.core.contracts import RiskLevel, Tool, ToolContext, ToolError, ToolResult
from assistant.github import (
    GitHubClient,
    ItemKind,
    ItemState,
    MergeMethod,
    ReviewEvent,
    branch_name,
    contains_secret,
    owner_name,
    repository_description,
    repository_name,
    repository_path,
    repository_slug,
    writable_path,
)
from assistant.github_workflows import WorkflowOptions

Repository = Annotated[str, AfterValidator(repository_name)]
Branch = Annotated[
    str,
    StringConstraints(strip_whitespace=True),
    AfterValidator(branch_name),
]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
CodePath = Annotated[str, AfterValidator(repository_path)]
WritePath = Annotated[str, AfterValidator(writable_path)]
CommitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
_MAX_COMMIT_CHARS = 16_000


class _NoArgs(BaseModel):
    pass


class RepositoryArgs(BaseModel):
    repository: Repository = Field(description="Разрешённый репозиторий в формате владелец/имя.")


class PageArgs(RepositoryArgs):
    page: int = Field(default=1, ge=1, le=1000)


class ListItemsArgs(PageArgs):
    kind: ItemKind = Field(description="issues для задач или pulls для pull requests.")
    state: ItemState = "open"


class GetItemArgs(RepositoryArgs):
    kind: ItemKind
    number: int = Field(gt=0)


class PullArgs(RepositoryArgs):
    model_config = ConfigDict(extra="forbid")

    number: int = Field(gt=0, description="Номер pull request.")


class ReviewPullArgs(PullArgs):
    page: int = Field(default=1, ge=1, le=1000)
    expected_head_sha: CommitSha | None = Field(
        default=None, description="head_sha с первой страницы."
    )
    expected_base_sha: CommitSha | None = Field(
        default=None, description="base_sha с первой страницы."
    )


class SubmitPullReviewArgs(PullArgs):
    head_sha: CommitSha = Field(description="head_sha из ревью PR.")
    event: ReviewEvent = Field(
        default="COMMENT", description="Для собственного PR используйте COMMENT."
    )
    body: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=3000)]

    @field_validator("body")
    @classmethod
    def _protect_secret(cls, value: str) -> str:
        if contains_secret(value):
            raise ValueError("Удалите значения, похожие на секреты, из текста ревью.")
        return value


class MergePullArgs(PullArgs):
    base: Branch = Field(description="Целевая ветка из ревью PR.")
    base_sha: CommitSha = Field(description="base_sha из ревью PR.")
    head_sha: CommitSha = Field(description="head_sha из ревью PR.")
    method: MergeMethod = Field(default="merge", description="Способ слияния GitHub.")


class ListRunsArgs(PageArgs):
    branch: Branch | None = None


class ListFilesArgs(RepositoryArgs):
    branch: Branch | None = Field(default=None, description="Без ветки используется основная.")
    path: str = Field(default="", description="Путь к каталогу от корня. Пустой путь — корень.")
    offset: int = Field(default=0, ge=0)

    @field_validator("path")
    @classmethod
    def _folder(cls, value: str) -> str:
        return repository_path(value) if value else ""


class ReadFileArgs(RepositoryArgs):
    branch: Branch | None = None
    path: CodePath
    start_line: int = Field(default=1, ge=1, description="Для продолжения возьми next_line.")


class CommitFile(BaseModel):
    path: WritePath
    content: str = Field(max_length=_MAX_COMMIT_CHARS, description="Полное содержимое файла.")

    @field_validator("content")
    @classmethod
    def _text_file(cls, value: str) -> str:
        if "\0" in value or contains_secret(value):
            raise ValueError("Для записи нужен текст без двоичных данных и секретов.")
        return value


class CreateCommitArgs(RepositoryArgs):
    base: Branch = Field(description="Исходная ветка прочитанных файлов.")
    base_sha: str = Field(pattern=r"^[0-9a-f]{40}$", description="commit_sha из чтения ветки.")
    branch: Branch = Field(description="Имя новой ветки, которой ещё нет в репозитории.")
    message: Title
    files: list[CommitFile] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def _validate_commit(self) -> Self:
        if self.base == self.branch:
            raise ValueError("Имя новой ветки должно отличаться от исходной.")
        names = {file.path for file in self.files}
        if len(names) != len(self.files):
            raise ValueError("Укажите каждый файл один раз.")
        if any(str(parent) in names for path in names for parent in PurePosixPath(path).parents):
            raise ValueError("Один путь не может одновременно быть файлом и каталогом.")
        if sum(len(file.content) for file in self.files) > _MAX_COMMIT_CHARS:
            raise ValueError("Содержимое файлов превышает лимит одной публикации.")
        if contains_secret(self.message):
            raise ValueError("Замените похожие на секрет данные в сообщении коммита.")
        return self


class CreateIssueArgs(RepositoryArgs):
    title: Title
    body: str = Field(default="", max_length=3000)

    @field_validator("title", "body")
    @classmethod
    def _protect_secret(cls, value: str) -> str:
        if contains_secret(value):
            raise ValueError("Замените похожие на секрет данные перед публикацией в GitHub.")
        return value


class CreatePullArgs(CreateIssueArgs):
    head: Branch = Field(description="Уже запушенная ветка этого репозитория.")
    base: Branch = Field(description="Целевая ветка этого репозитория.")

    @model_validator(mode="after")
    def _distinct_branches(self) -> Self:
        if self.head == self.base:
            raise ValueError("Исходная и целевая ветки должны отличаться.")
        return self


class CreateRepositoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner: Annotated[str, AfterValidator(owner_name)]
    name: Annotated[str, AfterValidator(repository_slug)]
    visibility: Literal["private", "public"] = "private"
    description: Annotated[str, AfterValidator(repository_description)] = ""


class PublishWorkflowArgs(RepositoryArgs):
    model_config = ConfigDict(extra="forbid")

    base: Branch = Field(description="Основная ветка репозитория.")
    base_sha: str = Field(pattern=r"^[0-9a-f]{40}$", description="commit_sha основной ветки.")
    branch: Branch = Field(description="Имя новой ветки для workflow.")
    workflow: WorkflowOptions = Field(default_factory=WorkflowOptions)

    @model_validator(mode="after")
    def _validate_workflow(self) -> Self:
        if self.branch.casefold() == self.base.casefold():
            raise ValueError("Укажите новую ветку для workflow.")
        self.workflow.render(self.base)
        return self


class _GitHubTool[ArgsT: BaseModel](Tool[ArgsT]):
    def __init__(self, client: GitHubClient) -> None:
        self._client = client

    def _owner_client(self, ctx: ToolContext) -> GitHubClient:
        if ctx.task.source != "owner" or ctx.task.private_integration != "github":
            raise ToolError("GitHub доступен владельцу в отдельной задаче /github ask.")
        return self._client


def _result(data: object) -> ToolResult:
    return ToolResult.ok(json.dumps(data, ensure_ascii=False))


class ListGitHubRepositoriesTool(_GitHubTool[_NoArgs]):
    name = "github_list_repositories"
    description = "Показать репозитории, разрешённые в локальных настройках ассистента."
    args_model = _NoArgs

    async def run(self, args: _NoArgs, ctx: ToolContext) -> ToolResult:
        client = self._owner_client(ctx)
        return _result(
            {
                "repositories": client.repositories,
                "repository_creation_owner": client.repository_creation_owner,
            }
        )


class RepositoryGrantArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repository: Repository = Field(description="Репозиторий владельца в формате владелец/имя.")


class AllowGitHubRepositoryTool(_GitHubTool[RepositoryGrantArgs]):
    name = "github_allow_repository"
    description = (
        "Запросить у владельца разрешение на указанный им репозиторий GitHub. "
        "После подтверждения сохраняет репозиторий в списке доступа для будущих задач."
    )
    args_model = RepositoryGrantArgs
    risk = RiskLevel.DANGEROUS

    async def run(self, args: RepositoryGrantArgs, ctx: ToolContext) -> ToolResult:
        repository = await self._owner_client(ctx).allow_repository(args.repository)
        return _result({"repository": repository, "allowed": True})


class ListGitHubItemsTool(_GitHubTool[ListItemsArgs]):
    name = "github_list_items"
    description = (
        "Список issues или pull requests указанного репозитория. "
        "Если запрошены другие записи, передай next_page из результата как page."
    )
    args_model = ListItemsArgs

    async def run(self, args: ListItemsArgs, ctx: ToolContext) -> ToolResult:
        items, next_page = await self._owner_client(ctx).list_items(
            args.repository, args.kind, args.state, args.page
        )
        return _result({"items": items, "next_page": next_page})


class GetGitHubItemTool(_GitHubTool[GetItemArgs]):
    name = "github_get_item"
    description = "Получить описание и статус одного issue или pull request по номеру."
    args_model = GetItemArgs

    async def run(self, args: GetItemArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).get_item(args.repository, args.kind, args.number)
        )


class ReviewGitHubPullTool(_GitHubTool[ReviewPullArgs]):
    name = "github_review_pull"
    description = (
        "Прочитать дифф PR для ревью. Вернуть изменения, точные SHA веток и проверки CI "
        "на первой странице. Для next_page передайте те же SHA."
    )
    args_model = ReviewPullArgs

    async def run(self, args: ReviewPullArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).review_pull(
                args.repository,
                args.number,
                args.page,
                expected_head_sha=args.expected_head_sha,
                expected_base_sha=args.expected_base_sha,
            )
        )


class SubmitGitHubPullReviewTool(_GitHubTool[SubmitPullReviewArgs]):
    name = "github_submit_pull_review"
    description = "Опубликовать ревью для проверенного коммита PR по поручению владельца."
    risk = RiskLevel.DANGEROUS
    args_model = SubmitPullReviewArgs

    async def run(self, args: SubmitPullReviewArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).submit_pull_review(
                ctx.task.id,
                args.repository,
                args.number,
                head_sha=args.head_sha,
                event=args.event,
                body=args.body,
            )
        )


class MergeGitHubPullTool(_GitHubTool[MergePullArgs]):
    name = "github_merge_pull"
    description = "Слить проверенный PR в указанную целевую ветку по поручению владельца."
    risk = RiskLevel.DANGEROUS
    args_model = MergePullArgs

    async def run(self, args: MergePullArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).merge_pull(
                args.repository,
                args.number,
                base=args.base,
                base_sha=args.base_sha,
                head_sha=args.head_sha,
                method=args.method,
            )
        )


class ListGitHubRunsTool(_GitHubTool[ListRunsArgs]):
    name = "github_list_runs"
    description = "Показать результаты запусков GitHub Actions в репозитории или ветке."
    args_model = ListRunsArgs

    async def run(self, args: ListRunsArgs, ctx: ToolContext) -> ToolResult:
        runs, next_page = await self._owner_client(ctx).list_runs(
            args.repository, args.page, args.branch
        )
        return _result({"runs": runs, "next_page": next_page})


class ListGitHubFilesTool(_GitHubTool[ListFilesArgs]):
    name = "github_list_files"
    description = (
        "Показать файлы и каталоги в ветке репозитория GitHub и получить commit_sha. "
        "Для продолжения списка передай next_offset."
    )
    args_model = ListFilesArgs

    async def run(self, args: ListFilesArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).list_files(
                args.repository, args.branch, args.path, args.offset
            )
        )


class ReadGitHubFileTool(_GitHubTool[ReadFileArgs]):
    name = "github_read_file"
    description = (
        "Прочитать обычный UTF-8 файл в ветке GitHub от start_line. "
        "Для продолжения передай next_line."
    )
    args_model = ReadFileArgs

    async def run(self, args: ReadFileArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).read_file(
                args.repository, args.branch, args.path, args.start_line
            )
        )


class PublishGitHubCommitTool(_GitHubTool[CreateCommitArgs]):
    name = "github_publish_commit"
    description = (
        "Создать один коммит и опубликовать его в новой ветке. "
        "Передай исходные ветку и commit_sha из свежего чтения, новую ветку, "
        "сообщение коммита и полные тексты изменяемых файлов. "
        "Работает только после точного подтверждения владельца."
    )
    args_model = CreateCommitArgs
    risk = RiskLevel.DANGEROUS

    async def run(self, args: CreateCommitArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).publish_commit(
                args.repository,
                base=args.base,
                base_sha=args.base_sha,
                branch=args.branch,
                message=args.message,
                files={file.path: file.content for file in args.files},
            )
        )


class CreateGitHubIssueTool(_GitHubTool[CreateIssueArgs]):
    name = "github_create_issue"
    description = "Создать issue по явной просьбе владельца после подтверждения текста."
    args_model = CreateIssueArgs
    risk = RiskLevel.DANGEROUS

    async def run(self, args: CreateIssueArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).create(
                ctx.task.id, args.repository, "issues", {"title": args.title, "body": args.body}
            )
        )


class CreateGitHubPullTool(_GitHubTool[CreatePullArgs]):
    name = "github_create_pull"
    description = (
        "Открыть обычный pull request, готовый к ревью, из опубликованной ветки "
        "того же репозитория. Вызови после подтверждённой публикации ветки. "
        "Перед открытием PR требуется отдельное подтверждение."
    )
    args_model = CreatePullArgs
    risk = RiskLevel.DANGEROUS
    draft = False

    async def run(self, args: CreatePullArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).create(
                ctx.task.id,
                args.repository,
                "pulls",
                {
                    "title": args.title,
                    "body": args.body,
                    "head": args.head,
                    "base": args.base,
                    "draft": self.draft,
                },
            )
        )


class CreateGitHubDraftPullTool(CreateGitHubPullTool):
    name = "github_create_draft_pull"
    description = (
        "Открыть черновик pull request из уже запушенной ветки того же репозитория. "
        "Используй, если владелец попросил черновик. Перед записью требуется подтверждение."
    )
    draft = True


class CreateGitHubRepositoryTool(_GitHubTool[CreateRepositoryArgs]):
    name = "github_create_repository"
    description = (
        "Создать репозиторий с начальным README через официальный GitHub MCP. "
        "Укажи имя и владельца. По умолчанию репозиторий закрытый. "
        "Выбирай public только по явной просьбе. Требуется подтверждение владельца."
    )
    args_model = CreateRepositoryArgs
    risk = RiskLevel.DANGEROUS

    async def run(self, args: CreateRepositoryArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).create_repository(
                args.owner,
                args.name,
                private=args.visibility == "private",
                description=args.description,
            )
        )


class PublishGitHubWorkflowTool(_GitHubTool[PublishWorkflowArgs]):
    name = "github_publish_workflow"
    description = (
        "Опубликовать шаблон CI для Python/uv в новой ветке. "
        "Укажи основную ветку и её свежий commit_sha из github_list_files. "
        "Выбери проверки tests, lint или build и способ запуска из параметров. "
        "Действующие workflow запрещено перезаписывать. Требуется подтверждение владельца."
    )
    args_model = PublishWorkflowArgs
    risk = RiskLevel.DANGEROUS

    async def run(self, args: PublishWorkflowArgs, ctx: ToolContext) -> ToolResult:
        return _result(
            await self._owner_client(ctx).publish_workflow(
                args.repository,
                base=args.base,
                base_sha=args.base_sha,
                branch=args.branch,
                workflow=args.workflow,
            )
        )


_READ_TOOLS = (
    ListGitHubRepositoriesTool,
    ListGitHubItemsTool,
    GetGitHubItemTool,
    ReviewGitHubPullTool,
    ListGitHubRunsTool,
    ListGitHubFilesTool,
    ReadGitHubFileTool,
)
_WRITE_TOOLS = (
    CreateGitHubIssueTool,
    CreateGitHubPullTool,
    CreateGitHubDraftPullTool,
    SubmitGitHubPullReviewTool,
    MergeGitHubPullTool,
)
GITHUB_TOOLS = frozenset(
    tool.name
    for tool in (
        *_READ_TOOLS,
        *_WRITE_TOOLS,
        AllowGitHubRepositoryTool,
        PublishGitHubCommitTool,
        CreateGitHubRepositoryTool,
        PublishGitHubWorkflowTool,
    )
)


def github_tools(client: GitHubClient) -> list[Tool[Any]]:
    tool_types = (*_READ_TOOLS, *_WRITE_TOOLS) if client.write_enabled else _READ_TOOLS
    tools: list[Tool[Any]] = [tool(client) for tool in tool_types]
    if client.can_grant_repository_access:
        tools.append(AllowGitHubRepositoryTool(client))
    if client.code_write_enabled:
        tools.append(PublishGitHubCommitTool(client))
    if client.repository_creation_owner is not None:
        tools.append(CreateGitHubRepositoryTool(client))
    if client.workflow_write_enabled and (
        client.can_grant_repository_access or client.repositories
    ):
        tools.append(PublishGitHubWorkflowTool(client))
    return tools
