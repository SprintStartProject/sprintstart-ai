# Exit-interview benchmark

Measures how much knowledge an exit interview gets out of a leaving person that is **not written down anywhere**, and how many questions it wastes. An interview design questions a **simulated leaver** about a seeded payments service whose hidden facts we know; a judge and a scorer compare what was recorded with the answer key.

## Pieces

| File | What it is |
| --- | --- |
| `project/` | The payments service the interview is about: Kotlin API and settlement, React web, deploy config, docs. |
| `history.yaml`, `build_project.py` | Its five-author git history, replayed into a real repository. |
| `facts.yaml` | The answer key: 45 facts, where each leaves a trace, who knows it, what unlocks its reason. **Never** goes into the built repository. |
| `personas.yaml` | The people who can be interviewed and what each knows. Felix wrote the FX code and has left. |
| `simulator.py` | Plays one persona. A fact's reason reaches the model only after a question named it (`unlock` terms), so a vague question can only get a vague answer. |
| `designs.py` | The interview designs under test. `b0` = the backend's fixed question list. |
| `judge.py` | An LLM decides which fact each question aims at and which facts each recorded answer states. |
| `score.py` | Turns judgments into numbers. Deterministic. |
| `runner.py` | Runs a design, judges and scores it. |

### Fact kinds

| Kind | Count | Meaning |
| --- | --- | --- |
| `hidden` | 25 | The project shows a trace (a line, a value, a commit) but never explains it. |
| `decoy` | 10 | Trace **and** a doc that explains it. Asking about it is waste. |
| `no_trace` | 5 | Only in someone's head. |
| `agent_memory` | 5 | Only in a persona's personal AI-agent memory; tellable only with `--with-memory`. |

## Metrics

| Metric | Definition |
| --- | --- |
| `recall@N` | Share of the persona's non-decoy facts recorded correctly within the first N questions (N = 10, 25, 50). |
| `wasted` | Share of questions aimed at no fact, at a decoy, or at a fact this persona does not hold. |
| `grounding (file)` / `(line)` | Of questions aimed at a fact with a file trace: share naming the file, and a line within ±3. |
| `fidelity` | Share of recorded answers that state at least one fact correctly. |
| `turns`, `minutes` | Cost of the run. |

Each design runs three times by default; the table shows mean ± spread.

### Packet metrics

For designs that record structured knowledge packets (`Turn.packet`, see `packets.py`), `packet_score.py` adds a second table. The judge grades the packet's statement exactly like a recorded answer.

| Metric | Definition |
| --- | --- |
| `fidelity` | Share of packets whose statement states at least one fact correctly. |
| `anchor (file)` / `anchor (line)` | Of packets whose fact has a file trace: share anchored to that file, and to a line within ±3. |
| `subject` | Share of packets filed under the person who was interviewed. |
| person recall | `person_recall` searches each fact's topic in a `PacketIndex`, naming the person and not, and returns the share of facts found by each. The gap is what structure buys over a flat search. |

`person_recall` needs a `PacketIndex` (`search(query, person, limit)`); the runner does not run it until a real knowledge store exists to plug in.

## Running it

1. Build the project repository and push it to GitHub:
   ```bash
   uv run python -m benchmarks.exit_interview.build_project ../exit-interview-bench
   ```
2. In SprintStart, create a project, connect that repository and wait for ingestion. Make the personas' emails (`personas.yaml`) project members if you want member matching.
3. Point the runner at the backend (see `backend.py`) and run:
   ```bash
   export BENCH_BACKEND_URL=http://localhost:8080 BENCH_PROJECT_ID=<uuid>
   export BENCH_KEYCLOAK_URL=http://localhost:8081/auth BENCH_USER=<pm> BENCH_PASSWORD=<pw>
   PYTHONPATH=src uv run python -m benchmarks.exit_interview.runner --design b0 --runs 3
   ```
   The simulator and judge use the LLM from `.env`. Transcripts and judgments land in `runs/` (git-ignored), so a score can be checked by hand.

## Adding a fact

1. Plant its trace in `project/` (or a commit in `history.yaml`) without explaining it anywhere.
2. Add it to `facts.yaml` with a `topic` (what the persona may say without the reason) and `unlock` terms (any one must appear in a question before the reason is given).
3. Add its id to the holders' `knows` in `personas.yaml`.
4. `uv run pytest tests/benchmarks` checks that every trace resolves to exactly one line and every holder exists.

## Adding a design

Implement `Design` in `designs.py` (a `name` and `run(interviewee, budget) -> list[Turn]`; set `recorded` on the turns whose answer the design stores), add its name to `DesignName` and wire it in `runner.design_for`.
