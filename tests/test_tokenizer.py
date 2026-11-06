from memcomp.tokenizer import render_member_for_storage


def test_is_real_qwen_bpe(tok):
    assert tok.info.vocab_size == 151665
    assert tok.info.revision and len(tok.info.revision) == 40
    # Known Qwen2.5 encodings (differ from tiktoken cl100k).
    assert tok.encode("Hello world") == [9707, 1879]
    assert tok.count("") == 0


def test_counts_are_deterministic_and_roundtrip(tok):
    text = "Run #12: F1 = 0.873 ± 0.004 on LoCoMo (seed 7); 汉字 too."
    assert tok.count(text) == tok.count(text) == len(tok.encode(text))
    assert tok.decode(tok.encode(text)) == text


def test_truncate_respects_budget(tok):
    text = "alpha beta gamma delta " * 50
    for n in (0, 1, 7, 33):
        out = tok.truncate(text, n)
        assert tok.count(out) <= n and text.startswith(out)
    assert tok.truncate("short", 100) == "short"


def test_structure_and_provenance_are_charged(tok):
    base = dict(memory_id="m_1", type="Fact", validity="current", origin="source_stated", content="lr=3e-4")
    plain = tok.count(render_member_for_storage(**base))
    with_ev = tok.count(render_member_for_storage(**base, evidence_refs=["ep_aaaaaaaaaaaa"]))
    with_links = tok.count(render_member_for_storage(**base, evidence_refs=["ep_aaaaaaaaaaaa"],
                                                     links=[("SUPPORTS", "m_2"), ("DEPENDS_ON", "m_3")]))
    assert plain < with_ev < with_links
    assert plain > tok.count("lr=3e-4")  # labels cost tokens too


def test_chat_count_injects_default_system(tok):
    with_sys = tok.count_chat([{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}])
    no_sys = tok.count_chat([{"role": "user", "content": "hi"}])
    assert no_sys > with_sys  # default Qwen system prompt is longer than "x"
