# Exit-interview benchmark

Measures how much knowledge an exit interview gets out of a leaving person that is **not written down anywhere**, and how many questions it wastes. This part is the material: a seeded payments service, its git history, and the answer key of what each person knows. Build the repository with:

```bash
uv run python -m benchmarks.exit_interview.build_project ../exit-interview-bench
```

## Pieces

| File | What it is |
| --- | --- |
| `project/` | The payments service the interview is about: Kotlin API and settlement, React web, deploy config, docs. |
| `history.yaml`, `build_project.py` | Its five-author git history, replayed into a real repository. |
| `facts.yaml` | The answer key: 45 facts, where each leaves a trace, who knows it, what unlocks its reason. **Never** goes into the built repository. |
| `personas.yaml` | The people who can be interviewed and what each knows. Felix wrote the FX code and has left. |

### Fact kinds

| Kind | Count | Meaning |
| --- | --- | --- |
| `hidden` | 25 | The project shows a trace (a line, a value, a commit) but never explains it. |
| `decoy` | 10 | Trace **and** a doc that explains it. Asking about it is waste. |
| `no_trace` | 5 | Only in someone's head. |
| `agent_memory` | 5 | Only in a persona's personal AI-agent memory; tellable only with `--with-memory`. |

## Adding a fact

1. Plant its trace in `project/` (or a commit in `history.yaml`) without explaining it anywhere.
2. Add it to `facts.yaml` with a `topic` (what the persona may say without the reason) and `unlock` terms (any one must appear in a question before the reason is given).
3. Add its id to the holders' `knows` in `personas.yaml`.
4. `uv run pytest tests/benchmarks` checks that every trace resolves to exactly one line and every holder exists.
