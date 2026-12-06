"""What a knowledge probe is, and the files probes are found in."""

from dataclasses import dataclass
from enum import StrEnum


class ProbeKind(StrEnum):
    """The kinds of trace that unwritten knowledge leaves in a project."""

    MAGIC_NUMBER = "magic_number"
    CONTEXT_LESS_COMMENT = "context_less_comment"
    UNEXPLAINED_CONFIG = "unexplained_config"
    DISABLED_TEST = "disabled_test"


class FileRole(StrEnum):
    """What a file is, which decides the detectors that read it."""

    CODE = "code"
    TEST = "test"
    CONFIG = "config"
    OTHER = "other"


@dataclass(frozen=True)
class SourceFile:
    """One file of the project, as the backend read it at one revision."""

    repository: str
    path: str
    text: str

    @property
    def lines(self) -> list[str]:
        """The file's lines, without line endings."""
        return self.text.splitlines()


@dataclass(frozen=True)
class Probe:
    """One place where knowledge that was never written down leaves a trace.

    ``strength`` (0 to 1) says how likely the place hides a reason only a person
    knows; it orders probes, it is not a probability.
    """

    kind: ProbeKind
    repository: str
    path: str
    line: int
    excerpt: str
    reason: str
    strength: float


_CODE = (".kt", ".kts", ".java", ".ts", ".tsx", ".js", ".jsx", ".py", ".go", ".rs")
_CONFIG = (".yml", ".yaml", ".properties", ".toml", ".env", ".conf", ".ini")
_TEST_MARKS = ("/test/", "/tests/", "/__tests__/", ".test.", ".spec.", "_test.")


def role_of(path: str) -> FileRole:
    """Classifies a file by its name and location."""
    lowered = path.lower()
    if lowered.endswith(_CONFIG):
        return FileRole.CONFIG
    if not lowered.endswith(_CODE):
        return FileRole.OTHER
    name = lowered.rsplit("/", 1)[-1]
    is_test = name.startswith("test_") or any(m in f"/{lowered}" for m in _TEST_MARKS)
    return FileRole.TEST if is_test else FileRole.CODE


def excerpt_of(line: str) -> str:
    """A line as it is shown with a probe: trimmed, at most 160 characters."""
    text = line.strip()
    return text if len(text) <= 160 else text[:157] + "..."
