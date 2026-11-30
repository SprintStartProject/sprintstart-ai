from benchmarks.exit_interview.catalog import (
    FactId,
    FactKind,
    PersonaKey,
    facts_held_by,
    line_span,
    load_facts,
    load_personas,
)


def test_every_file_trace_points_at_exactly_one_line():
    for fact in load_facts().values():
        has_file = fact.trace is not None and fact.trace.path is not None

        assert (line_span(fact) is not None) == has_file, fact.id


def test_every_fact_a_persona_knows_is_in_the_key():
    facts = load_facts()

    for persona in load_personas().values():
        assert set(persona.knows + persona.memory_facts) <= facts.keys()


def test_every_fact_has_a_holder_who_is_a_persona():
    personas = load_personas().keys()

    for fact in load_facts().values():
        assert set(fact.holders) <= personas, fact.id


def test_memory_facts_count_only_when_the_memory_is_shared():
    hiro = load_personas()[PersonaKey("hiro")]

    without = {fact.id for fact in facts_held_by(hiro, with_memory=False)}
    with_memory = {fact.id for fact in facts_held_by(hiro, with_memory=True)}

    assert FactId("M01") not in without
    assert with_memory - without == {FactId("M01"), FactId("M02")}


def test_decoys_name_the_document_that_explains_them():
    decoys = [f for f in load_facts().values() if f.kind is FactKind.DECOY]

    assert decoys
    assert all(fact.documented_in for fact in decoys)
    assert not any(fact.counts_for_recall for fact in decoys)
