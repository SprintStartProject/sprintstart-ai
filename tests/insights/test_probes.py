import pytest

from insights.probes import ProbeKind, SourceFile, find_probes
from insights.probes.comments import context_less_comments, has_comment_near
from insights.probes.config import settings_of, unexplained_config
from insights.probes.model import FileRole, excerpt_of, role_of
from insights.probes.numbers import magic_numbers
from insights.probes.tests_disabled import disabled_tests


def code(text: str, path: str = "src/App.kt") -> SourceFile:
    return SourceFile("acme/app", path, text)


def lines_of(probes: list) -> list[int]:
    return [p.line for p in probes]


@pytest.mark.parametrize(
    ("path", "role"),
    [
        ("src/main/kotlin/App.kt", FileRole.CODE),
        ("src/test/kotlin/AppTest.kt", FileRole.TEST),
        ("web/src/useRefund.test.ts", FileRole.TEST),
        ("tests/test_app.py", FileRole.TEST),
        ("deploy/application-prod.yml", FileRole.CONFIG),
        ("docs/README.md", FileRole.OTHER),
    ],
)
def test_files_are_classified_by_name_and_place(path: str, role: FileRole) -> None:
    assert role_of(path) is role


def test_long_lines_are_cut_in_excerpts() -> None:
    assert excerpt_of("  " + "x" * 200).endswith("...")
    assert len(excerpt_of("x" * 200)) == 160


# --- magic numbers --------------------------------------------------------------


def test_a_number_in_a_comparison_is_a_strong_probe() -> None:
    probes = magic_numbers(code("val x = 1\nif (lines.size > 37) {\n}"))

    assert lines_of(probes) == [2]
    assert probes[0].strength == pytest.approx(0.65)
    assert "37" in probes[0].reason


def test_a_duration_is_a_probe() -> None:
    probes = magic_numbers(code("private val retention = Duration.ofHours(72)"))

    assert probes[0].strength == pytest.approx(0.6)


def test_a_call_opened_on_an_earlier_line_still_counts_as_timing() -> None:
    text = "setTimeout(() => {\n  go();\n}, 1500);"

    probes = magic_numbers(code(text, "web/Form.tsx"))

    assert probes[0].line == 3
    assert probes[0].strength == pytest.approx(0.6)


@pytest.mark.parametrize(
    "line",
    [
        "val first = list[0] + 1",
        "if (status == 404) return null",
        "val millis = seconds * 1000",
        "val day = 24 * 60 * 60 * 1000",
        'log.info("retrying 37 times")',
        "import java.time.Duration",
    ],
)
def test_trivia_is_not_a_probe(line: str) -> None:
    assert magic_numbers(code(line)) == []


def test_even_two_counts_in_a_slicing_call() -> None:
    probes = magic_numbers(code("    .drop(2)"))

    assert lines_of(probes) == [1]


def test_a_number_written_as_a_string_counts() -> None:
    probes = magic_numbers(code('val tolerance = BigDecimal("0.05")'))

    assert "0.05" in probes[0].reason


def test_an_attached_comment_weakens_a_probe() -> None:
    text = "// Provider limit, see docs/limits.md\nif (n > 37) chunk()"

    assert magic_numbers(code(text))[0].strength == pytest.approx(0.26)


def test_a_class_comment_further_up_does_not_explain_a_value() -> None:
    lines = ["/** Reconciles. */", "class Reconciliation(", "    val t = 0.05,"]

    assert has_comment_near(lines, 0)
    assert not has_comment_near(lines, 2)


def test_hard_coded_ids_and_paths_are_probes() -> None:
    text = 'val gross = setOf("C-10042")\nval spool = Path.of("/var/spool/manual")'

    probes = magic_numbers(code(text))

    assert [p.reason for p in probes] == [
        "the hard-coded id C-10042",
        "the hard-coded filesystem path /var/spool/manual",
    ]


def test_algorithm_names_are_not_ids() -> None:
    assert magic_numbers(code('MessageDigest.getInstance("SHA-2560")')) == []


# --- comments -------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "// do not change the rounding mode",
        "replicas: 1 # keep at 1!!",
        "// HACK: see Hiro",
        "# temporary until the migration",
    ],
)
def test_warnings_without_a_reason_are_probes(line: str) -> None:
    probes = context_less_comments(code(line))

    assert [p.kind for p in probes] == [ProbeKind.CONTEXT_LESS_COMMENT]


def test_a_warning_that_names_a_ticket_is_explained() -> None:
    assert context_less_comments(code("// do not change, see PAY-114")) == []


def test_a_long_warning_is_weaker() -> None:
    long = "// do not change this because the bank reconciles per batch and rounds"

    assert context_less_comments(code(long))[0].strength == pytest.approx(0.45)


def test_a_hash_inside_code_is_not_a_comment() -> None:
    assert context_less_comments(code('val color = "#fff" + "!!"')) == []


# --- config ---------------------------------------------------------------------

PROD = """\
payment:
  retry:
    max-attempts: 7
    first-delay: 1m
server:
  port: 8080
db:
  url: ${DB_URL}
features:
  skip-fx-fee: true
  # pinned by the bank
  read-timeout: 90s
"""
STAGING = "payment:\n  retry:\n    max-attempts: 3\n"


def test_settings_are_read_under_their_dotted_keys() -> None:
    settings = settings_of(code(PROD, "deploy/application-prod.yml"))

    assert settings[0].key == "payment.retry.max-attempts"
    assert settings[0].value == "7"
    assert settings[0].line == 3


def test_a_value_that_differs_between_environments_is_strongest() -> None:
    prod = code(PROD, "deploy/application-prod.yml")
    staging = code(STAGING, "deploy/application-staging.yml")

    probes = unexplained_config(prod, [staging])

    by_key = {p.excerpt.split(":")[0]: p for p in probes}
    assert by_key["max-attempts"].strength == pytest.approx(0.8)
    assert "3 in another environment" in by_key["max-attempts"].reason
    assert by_key["first-delay"].strength == pytest.approx(0.55)
    assert "skip-fx-fee" in by_key


def test_ports_placeholders_and_commented_settings_are_not_probes() -> None:
    probes = unexplained_config(code(PROD, "deploy/application-prod.yml"), [])

    excerpts = " ".join(p.excerpt for p in probes)
    assert "port" not in excerpts
    assert "DB_URL" not in excerpts
    assert "read-timeout" not in excerpts


def test_staging_values_are_weaker_than_production() -> None:
    staging = code(STAGING, "deploy/application-staging.yml")
    prod = code(PROD, "deploy/application-prod.yml")

    probe = unexplained_config(staging, [prod])[0]

    assert probe.strength == pytest.approx(0.48)


def test_schedules_and_waits_in_workflows_are_probes() -> None:
    text = 'cron: "0 15 2 * * *"\nsteps:\n  - run: sleep 600\n'

    probes = unexplained_config(code(text, ".github/workflows/release.yml"), [])

    assert lines_of(probes) == [1, 3]


# --- disabled tests -------------------------------------------------------------


@pytest.mark.parametrize(
    "line", ["@Disabled", "@Ignore", "it.skip('x', () => {})", "xit('x')"]
)
def test_tests_switched_off_without_a_reason_are_probes(line: str) -> None:
    assert len(disabled_tests(code(line, "src/test/AppTest.kt"))) == 1


def test_a_test_switched_off_with_a_reason_is_not() -> None:
    assert disabled_tests(code('@Disabled("flaky on CI, PAY-9")')) == []


# --- all together ---------------------------------------------------------------


def test_find_probes_orders_by_strength_and_respects_the_limit() -> None:
    files = [
        code("val a = Duration.ofHours(72)\nif (n > 37) go()", "src/A.kt"),
        code("@Disabled\nfun test() {}", "src/test/ATest.kt"),
        code("# Title", "docs/README.md"),
    ]

    probes = find_probes(files, limit=2)

    assert [p.kind for p in probes] == [
        ProbeKind.DISABLED_TEST,
        ProbeKind.MAGIC_NUMBER,
    ]
    assert probes[1].line == 2


def test_one_probe_per_line_and_weak_probes_dropped() -> None:
    text = "val x = n % 7 // do not touch"

    probes = find_probes([code(text)], limit=10)

    assert [p.kind for p in probes] == [ProbeKind.CONTEXT_LESS_COMMENT]
