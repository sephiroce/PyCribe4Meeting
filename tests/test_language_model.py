from io import BytesIO
from pathlib import Path
from subprocess import CompletedProcess

import numpy as np
import pytest

from app.kenlm import NgramTraining, arpa_tables, find_lmplz, train_ngram, write_witten_bell
from app.context_bias import HASH_MODULUS, ContextFst, contextual_phrases
from app.language_model import MAX_BACKGROUND_LOG_LOSS, build_adapted_models, corpus_lines, read_corpus_file, tokenized_corpus


def test_corpus_lines_accepts_text_and_json():
    assert corpus_lines("회의 일정\n프로젝트 진행") == ["회의 일정", "프로젝트 진행"]
    assert corpus_lines("[회의 안건]\n프로젝트 진행") == ["[회의 안건]", "프로젝트 진행"]
    assert corpus_lines('{"terms":["회의"],"examples":[{"text":"진행 상황"}]}') == ["회의", "진행 상황"]
    assert corpus_lines('"회의 일정"') == ["회의 일정"]
    with pytest.raises(ValueError, match="JSON 형식"):
        corpus_lines('{"terms": ["회의"}')
    with pytest.raises(ValueError, match="문자열"):
        corpus_lines('{"id": 23}')


def test_read_corpus_file_validates_json_and_preserves_bom_encoded_text(tmp_path):
    text = tmp_path / "meeting.txt"
    text.write_text("[회의 안건]\n데이터 플랫폼", encoding="utf-8-sig")
    assert read_corpus_file(text) == "[회의 안건]\n데이터 플랫폼"
    data = tmp_path / "meeting.json"
    data.write_text('{"terms":["회의"]}', encoding="utf-8-sig")
    assert corpus_lines(read_corpus_file(data)) == ["회의"]
    data.write_text("[회의 안건]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON 형식"):
        read_corpus_file(data)


def test_oov_terms_are_excluded_without_learning_across_them(tmp_path):
    token_file = tmp_path / "tokens.txt"
    token_file.write_text("<blk> 0\n<sos/eos> 1\n<unk> 2\n▁회의 3\n를 4\n▁시작 5\n▁일정 6\n", encoding="utf-8")
    corpus = tokenized_corpus(token_file, "회의를 𠮷 시작", 7)
    assert corpus.text == "3 4 gap 5\n" and corpus.skipped == 1
    assert corpus.terms == ((3, 4), (5,))
    with pytest.raises(ValueError, match="표현할 수 있는"):
        tokenized_corpus(token_file, "𠮷", 7)


def test_sentencepiece_uses_acoustic_piece_ids_and_skips_its_unknown_tokens(tmp_path):
    spm = pytest.importorskip("sentencepiece")
    writer = BytesIO()
    spm.SentencePieceTrainer.train(sentence_iterator=iter(["김민수 안건", "김민수 일정", "회의 안건"] * 3),
                                   model_writer=writer, model_type="bpe", vocab_size=23,
                                   hard_vocab_limit=False, minloglevel=2)
    tokenizer = tmp_path / "bpe.model"
    tokenizer.write_bytes(writer.getvalue())
    processor = spm.SentencePieceProcessor(model_proto=writer.getvalue())
    pieces = list(reversed([processor.id_to_piece(i) for i in range(3, processor.vocab_size())]))
    token_file = tmp_path / "tokens.txt"
    token_file.write_text("<blk> 0\n<sos/eos> 1\n<unk> 2\n" +
                          "\n".join(f"{piece} {index}" for index, piece in enumerate(pieces, 3)), encoding="utf-8")
    corpus = tokenized_corpus(token_file, "김민수 𠮷 안건", len(pieces) + 3, tokenizer_path=tokenizer)
    first = pieces.index(processor.encode("김민수", out_type=str)[0]) + 3
    assert corpus.text.startswith(f"{first} ") and " gap " in corpus.text
    assert "SentencePiece" in corpus.tokenizer and corpus.skipped == 1


def test_sparse_corpus_uses_witten_bell_at_the_requested_order(tmp_path):
    try:
        find_lmplz()
    except FileNotFoundError:
        pytest.skip("Build KenLM and add lmplz to PATH to test training.")
    model = train_ngram("3 4 5 6 7 8\n3 4 5 6 7 9\n", 5, tmp_path)
    assert model.smoothing == "Witten–Bell" and "5-gram" in model.warning
    assert "ngram 5=6" in model.arpa.read_text(encoding="ascii")
    tables = arpa_tables(model.arpa, 11, 5, 0.15)
    assert np.all(tables["base"][[0, 1, 2, 10]] == 0)
    assert np.all(tables["known"][[0, 1, 2, 10]] == 0)


def test_balanced_corpus_retains_modified_kneser_ney(tmp_path):
    try:
        find_lmplz()
    except FileNotFoundError:
        pytest.skip("Build KenLM and add lmplz to PATH to test training.")
    # Give trailing tokens one through four distinct predecessors and vary bigram frequencies.
    groups = (8, 6, 4, 2)
    lines = []
    for distinct, size in enumerate(groups, 1):
        first = 10 + sum(groups[:distinct - 1])
        for target in range(first, first + size):
            for j in range(distinct):
                lines.extend([f"{3 + j} {target}"] * (j + 1))
    model = train_ngram("\n".join(lines) + "\n", 2, tmp_path)
    assert model.smoothing == "KenLM Modified Kneser–Ney" and not model.warning


def test_n4_boundary_switches_to_witten_bell_even_if_kenlm_exits_successfully(tmp_path, monkeypatch):
    monkeypatch.setattr("app.kenlm.find_lmplz", lambda: Path("lmplz"))

    def run(command, **kwargs):
        (kwargs["cwd"] / "meeting.arpa").write_text("provisional KenLM artifact", encoding="ascii")
        return CompletedProcess(command, 0, stderr=b"Statistics:\n1 7 D1=0.4 D2=0.8 D3+=1.2\n2 8 D1=0.5 D2=1.0 D3+=3\n")

    monkeypatch.setattr("app.kenlm.subprocess.run", run)
    model = train_ngram("3 4\n3 5\n", 2, tmp_path)
    assert model.smoothing == "Witten–Bell" and "2-gram의 D3+" in model.warning
    assert "provisional" not in model.arpa.read_text(encoding="ascii")


def test_witten_bell_probabilities_interpolate_and_normalize(tmp_path):
    arpa = tmp_path / "model.arpa"
    write_witten_bell("3 4\n3 5\n", 2, arpa)
    entries = {}
    for line in arpa.read_text(encoding="ascii").splitlines():
        if "\t" in line:
            score, phrase, *backoff = line.split("\t")
            entries[tuple(phrase.split())] = (10 ** float(score), 10 ** float(backoff[0]) if backoff else 1)
    assert entries[("4",)][0] == pytest.approx(0.18)
    assert entries[("3", "4")][0] == pytest.approx(0.34)
    assert entries[("3",)][1] == pytest.approx(0.50)
    conditional = [entries[("3", token)][0] if ("3", token) in entries
                   else entries[("3",)][1] * entries[(token,)][0]
                   for token in ("3", "4", "5", "</s>", "<unk>")]
    assert conditional[0] == pytest.approx(0.14) and sum(conditional) == pytest.approx(1.0)


def test_unrelated_kenlm_errors_propagate(tmp_path, monkeypatch):
    monkeypatch.setattr("app.kenlm.find_lmplz", lambda: Path("lmplz"))
    monkeypatch.setattr("app.kenlm.subprocess.run", lambda command, **_:
                        CompletedProcess(command, 1, stderr=b"Could not write model: disk is full."))
    with pytest.raises(ValueError, match="disk is full"):
        train_ngram("3 4\n", 2, tmp_path)
    assert not (tmp_path / "meeting.arpa").exists()


def test_context_fst_refunds_incomplete_and_inside_word_matches():
    fst = ContextFst({(4, 5, 6): (0, 0.5), (3, 4, 5, 6): (1, 1.5)}, {3, 4, 8})
    tables = fst.compile(vocab_size=10, acoustic_context=2)
    rows = {tuple(row[row >= 0]): index for index, row in enumerate(tables["histories"])}

    def score(tokens):
        state = ()
        total = 0.0
        for token in tokens:
            row = rows[state]
            first, last = tables["offsets"][row:row + 2]
            increment = sum(value for candidate, value in zip(tables["indices"][first:last],
                                                              tables["updates"][first:last]) if candidate == token)
            total += increment + tables["completions"][row] * tables["boundary"][token] - tables["pending"][row]
            state = fst.advance(state, token)
        return total

    assert score((3, 4)) > score((4,)) > 0
    assert score((3, 4, 5, 7)) == pytest.approx(0)  # A mismatching continuation repays the preview.
    assert score((3, 4, 5, 6, 7)) == pytest.approx(0)  # A longer unrelated word shares the term pieces.
    assert score((4, 5, 6, 8)) == pytest.approx(0.5)
    assert score((3, 4, 5, 6, 8)) == pytest.approx(1.5)


def test_mines_prefixes_only_for_whole_target_terms():
    empty_lm = {"keys": [0]}
    patterns = contextual_phrases(((4, 5),), ((3, 4, 5, 8), (9, 4, 5, 7)), {3, 4, 8, 9}, {3, 4, 8, 9},
                                  empty_lm, 10, 3, 0.15)
    assert patterns.keys() == {(4, 5), (3, 4, 5)}
    assert patterns[(3, 4, 5)][1] > patterns[(4, 5)][1]


@pytest.mark.parametrize("opset_version", [13, 18])
def test_context_fusion_helps_early_candidates_and_caps_background_loss(tmp_path: Path, opset_version, monkeypatch):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    token_file = tmp_path / "tokens.txt"
    token_file.write_text("<blk> 0\n<sos/eos> 1\n<unk> 2\n▁소개 3\n▁데이 4\n터 5\n▁플랫 6\n폼 7\n▁오늘 8\n"
                          "▁회의 9\n▁자료 10\n프 11\n▁시작 12\n를 13\n",
                          encoding="utf-8")
    arpa = tmp_path / "test.arpa"
    arpa.write_text("\\1-grams:\n" + "\n".join(f"-1 {token}" for token in range(3, 14)) + "\n\\end\\",
                    encoding="ascii")
    monkeypatch.setattr("app.language_model.train_ngram", lambda _text, order, _output:
                        NgramTraining(arpa, "Witten–Bell") if order == 5 else None)
    corpus = '{"terms":["데이터 플랫폼"],"sentences":["소개 데이터 플랫폼 회의", "오늘 회의 시작"]}'
    weight = 1.0
    decoder = tmp_path / "orig-decoder.onnx"
    joiner = tmp_path / "orig-joiner.onnx"

    y = helper.make_tensor_value_info("y", TensorProto.INT64, ["N", 2])
    vector = helper.make_tensor_value_info("decoder_out", TensorProto.FLOAT, ["N", 2])
    encoder = helper.make_tensor_value_info("encoder_out", TensorProto.FLOAT, ["N", 2])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", 14])
    opset = [helper.make_opsetid("", opset_version)]
    onnx.save(helper.make_model(helper.make_graph([
        helper.make_node("Cast", ["y"], ["decoder_out"], to=TensorProto.FLOAT),
    ], "decoder", [y], [vector]), opset_imports=opset), decoder)
    onnx.save(helper.make_model(helper.make_graph([
        helper.make_node("Add", ["encoder_out", "decoder_out"], ["joint"]),
        helper.make_node("MatMul", ["joint", "weights"], ["logits"]),
    ], "joiner", [encoder, vector], [logits], [numpy_helper.from_array(np.ones((2, 14), dtype=np.float32), "weights")]),
        opset_imports=opset), joiner)

    working = tmp_path / "adapted"
    working.mkdir()
    original = [decoder.read_bytes(), joiner.read_bytes()]
    adapted_decoder, adapted_joiner = build_adapted_models(decoder, joiner, token_file, corpus, weight, working, order=5)
    assert original == [decoder.read_bytes(), joiner.read_bytes()]
    contexts = np.array([[-1, -1, -1, -1, 0], [-1, -1, -1, -1, 3], [-1, -1, -1, -1, 8],
                         [3, 4, 5, 6, 7], [-1, 8, 4, 5, 6], [-1, 3, 4, 5, 6]], dtype=np.int64)
    encoder_batch = np.zeros((len(contexts), 2), dtype=np.float32)
    plain_decoder_out, = ReferenceEvaluator(str(decoder)).run(None, {"y": contexts[:, -2:]})
    adapted_decoder_out, = ReferenceEvaluator(str(adapted_decoder)).run(None, {"meeting_history": contexts})
    np.testing.assert_array_equal(adapted_decoder_out[:, :2], plain_decoder_out)
    baseline_logits, = ReferenceEvaluator(str(joiner)).run(None, {
        "encoder_out": encoder_batch, "decoder_out": plain_decoder_out,
    })
    fused_logits, = ReferenceEvaluator(str(adapted_joiner)).run(None, {
        "encoder_out": encoder_batch, "meeting_decoder_in": adapted_decoder_out,
    })
    baseline_logprob = baseline_logits - np.logaddexp.reduce(baseline_logits, axis=1, keepdims=True)
    fused_logprob = fused_logits - np.logaddexp.reduce(fused_logits, axis=1, keepdims=True)
    np.testing.assert_allclose(fused_logprob[:, :3], baseline_logprob[:, :3], rtol=1e-6, atol=1e-6)
    assert np.min(fused_logprob - baseline_logprob) >= -MAX_BACKGROUND_LOG_LOSS * weight - 1e-5
    np.testing.assert_allclose(fused_logprob[0], fused_logprob[2], atol=1e-6)  # Unrelated context stays at the root.
    assert fused_logits[0].argmax() == fused_logits[1].argmax() == 4  # First piece gets its boost before TopK.
    assert fused_logprob[1, 4] > fused_logprob[0, 4]
    assert fused_logprob[5, 7] > fused_logprob[4, 7]  # Same acoustic context, different trigger.
    assert fused_logprob[3, 12] > fused_logprob[3, 11]  # Word boundary confirms the completed phrase.

    # A matching hash alone must never activate a contextual suffix.
    model = onnx.load(adapted_decoder)
    keys = next(tensor for tensor in model.graph.initializer if tensor.name == "meeting_keys")
    histories = next(tensor for tensor in model.graph.initializer if tensor.name == "meeting_histories")
    stored = numpy_helper.to_array(histories).copy()
    stored[np.searchsorted(numpy_helper.to_array(keys), HASH_MODULUS + 3), -1] = 8
    histories.CopyFrom(numpy_helper.from_array(stored, histories.name))
    collision_out, = ReferenceEvaluator(model).run(None, {"meeting_history": contexts[1:2]})
    assert collision_out[0, -1] == 0
