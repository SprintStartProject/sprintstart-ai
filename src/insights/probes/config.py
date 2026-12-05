"""Settings whose value nobody explained, above all ones that differ per environment."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from insights.probes.comments import comment_text
from insights.probes.model import Probe, ProbeKind, SourceFile, excerpt_of

_ENTRY = re.compile(r"^(\s*)-?\s*([\w.\-]+)\s*[:=]\s*(.*?)\s*$")
_TUNING = re.compile(
    r"timeout|retr(?:y|ies)|attempts|max|min|limit|size|pool|cron|interval|ttl"
    r"|delay|replicas|threshold|window|batch",
    re.IGNORECASE,
)
_FLAG = re.compile(r"flag|feature|skip|enable|disable", re.IGNORECASE)
_NUMERIC = re.compile(r"^[\"']?\d[\d_]*(?:\.\d+)?(?:ms|s|m|h|d)?[\"']?$")
_CRON = re.compile(r"^[\"']?[\d*/,\-]+(?:\s+[\d*/,\-?A-Z]+){4,5}[\"']?$")
_SHELL_WAIT = re.compile(r"\bsleep\s+\d+")
_IGNORED_KEYS = {"port", "version", "tag", "apiversion"}
_SECONDARY = re.compile(r"staging|dev|test|local|sandbox", re.IGNORECASE)


@dataclass(frozen=True)
class Setting:
    """One leaf setting of a config file, under its full dotted key."""

    key: str
    value: str
    line: int
    commented: bool


def _value_and_comment(raw: str) -> tuple[str, bool]:
    """Splits a value from a trailing `` # comment``."""
    if " #" in raw:
        value, _ = raw.split(" #", 1)
        return value.strip(), True
    return raw, False


def settings_of(file: SourceFile) -> list[Setting]:
    """The file's leaf settings, keyed by the path of their parents (YAML indent)."""
    parents: list[tuple[int, str]] = []
    found: list[Setting] = []
    lines = file.lines
    for index, line in enumerate(lines):
        entry = _ENTRY.match(line)
        if entry is None or line.lstrip().startswith("#"):
            continue
        indent, key, raw = len(entry.group(1)), entry.group(2), entry.group(3)
        parents = [(i, k) for i, k in parents if i < indent]
        value, trailing = _value_and_comment(raw)
        if value in ("", "|", ">"):
            parents.append((indent, key))
            continue
        above = index > 0 and comment_text(lines[index - 1]) is not None
        dotted = ".".join([*(k for _, k in parents), key])
        found.append(Setting(dotted, value, index + 1, trailing or above))
    return found


def _is_tuning(setting: Setting) -> bool:
    """A number, duration, schedule or flag someone chose deliberately."""
    leaf = setting.key.rsplit(".", 1)[-1].lower()
    if leaf in _IGNORED_KEYS or "${" in setting.value:
        return False
    if _CRON.match(setting.value) or _SHELL_WAIT.search(setting.value):
        return True
    if setting.value.lower() in ("true", "false"):
        return bool(_FLAG.search(setting.key))
    return bool(_NUMERIC.match(setting.value)) and bool(_TUNING.search(setting.key))


def _strength(setting: Setting, path: str, elsewhere: dict[str, str]) -> float:
    """Stronger when another environment sets the same key differently; weaker
    in a staging or local file, so the production value is the one asked about."""
    differs = setting.key in elsewhere and elsewhere[setting.key] != setting.value
    strength = 0.8 if differs else 0.55
    return strength * 0.6 if _SECONDARY.search(path) else strength


def unexplained_config(file: SourceFile, siblings: Sequence[SourceFile]) -> list[Probe]:
    """Deliberate-looking settings without a comment on or above their line.

    ``siblings`` are the other config files of the same directory (other
    environments), used to spot values that differ between them.
    """
    elsewhere = {s.key: s.value for f in siblings for s in settings_of(f)}
    probes: list[Probe] = []
    for setting in settings_of(file):
        if setting.commented or not _is_tuning(setting):
            continue
        differs = setting.key in elsewhere and elsewhere[setting.key] != setting.value
        reason = f"{setting.key} = {setting.value}" + (
            f", but {elsewhere[setting.key]} in another environment" if differs else ""
        )
        probes.append(
            Probe(
                kind=ProbeKind.UNEXPLAINED_CONFIG,
                repository=file.repository,
                path=file.path,
                line=setting.line,
                excerpt=excerpt_of(file.lines[setting.line - 1]),
                reason=reason + ", not explained",
                strength=_strength(setting, file.path, elsewhere),
            )
        )
    return probes
