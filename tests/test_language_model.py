from io import BytesIO
from math import log
from pathlib import Path

import numpy as np
import pytest

from app.kenlm import arpa_tables, find_lmplz, train_kenlm
from app.language_model import build_adapted_models, corpus_lines, read_corpus_file, tokenized_corpus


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
    tokens, _, skipped = tokenized_corpus(token_file, "회의를 𠮷 시작", 7)
    assert tokens == "3 4 gap 5\n" and skipped == 1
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
    tokens, source, skipped = tokenized_corpus(token_file, "김민수 𠮷 안건", len(pieces) + 3, tokenizer_path=tokenizer)
    first = pieces.index(processor.encode("김민수", out_type=str)[0]) + 3
    assert tokens.startswith(f"{first} ") and " gap " in tokens
    assert "SentencePiece" in source and skipped == 1


def test_kenlm_trains_requested_order_with_sparse_counts(tmp_path):
    try:
        find_lmplz()
    except FileNotFoundError:
        pytest.skip("Build KenLM and add lmplz to PATH to test training.")
    arpa = train_kenlm("3 4 5 6 7 8\n3 4 5 6 7 9\n", 5, tmp_path)
    assert "ngram 5=" in arpa.read_text(encoding="ascii")
    tables = arpa_tables(arpa, 11, 5, 0.15)
    assert np.all(tables["base"][[0, 1, 2, 10]] == 0)
    assert np.all(tables["known"][[0, 1, 2, 10]] == 0)


@pytest.mark.parametrize("opset_version", [13, 18])
def test_fivegram_tracks_full_history_and_preserves_special_logprob(tmp_path: Path, opset_version, monkeypatch):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    token_file = tmp_path / "tokens.txt"
    token_file.write_text("<blk> 0\n<sos/eos> 1\n<unk> 2\n▁회의 3\n를 4\n▁시작 5\n▁일정 6\n▁점검 7\n▁안건 8\n",
                          encoding="utf-8")
    arpa = tmp_path / "test.arpa"
    arpa.write_text("\n".join((r"\1-grams:", "-1 <s> 0", "-1 3", "-1 4 -0.1", "-1 5", "-1 6", "-1 7",
                               r"\2-grams:", "-1 3 4 -0.2", r"\3-grams:", "-0.04 3 4 5",
                               r"\4-grams:", "-1 <s> 6 3 4 -0.3", r"\5-grams:", "-0.03 <s> 6 3 4 7", "\\end\\")),
                    encoding="ascii")
    monkeypatch.setattr("app.language_model.train_kenlm", lambda _text, order, _output: arpa if order == 5 else None)
    corpus = '["회의를 시작", "회의를 시작", "일정"]'
    weight = 0.15
    decoder = tmp_path / "orig-decoder.onnx"
    joiner = tmp_path / "orig-joiner.onnx"

    y = helper.make_tensor_value_info("y", TensorProto.INT64, ["N", 2])
    vector = helper.make_tensor_value_info("decoder_out", TensorProto.FLOAT, ["N", 2])
    encoder = helper.make_tensor_value_info("encoder_out", TensorProto.FLOAT, ["N", 2])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", 9])
    opset = [helper.make_opsetid("", opset_version)]
    onnx.save(helper.make_model(helper.make_graph([
        helper.make_node("Cast", ["y"], ["decoder_out"], to=TensorProto.FLOAT),
    ], "decoder", [y], [vector]), opset_imports=opset), decoder)
    onnx.save(helper.make_model(helper.make_graph([
        helper.make_node("Add", ["encoder_out", "decoder_out"], ["joint"]),
        helper.make_node("MatMul", ["joint", "weights"], ["logits"]),
    ], "joiner", [encoder, vector], [logits], [numpy_helper.from_array(np.ones((2, 9), dtype=np.float32), "weights")]),
        opset_imports=opset), joiner)

    working = tmp_path / "adapted"
    working.mkdir()
    original = [decoder.read_bytes(), joiner.read_bytes()]
    adapted_decoder, adapted_joiner = build_adapted_models(decoder, joiner, token_file, corpus, weight, working, order=5)
    assert original == [decoder.read_bytes(), joiner.read_bytes()]
    contexts = np.array([[-1, -1, -1, 0], [0, 6, 3, 4], [0, 7, 3, 4], [7, 7, 7, 7]], dtype=np.int64)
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
    # Hand-score an exact 5-gram, a trigram backoff and the unigram floor.
    log10_probs = np.array([[-1, -1, -1, -1, -1], [-1.6, -1.6, -0.34, -1.6, -0.03],
                            [-1.3, -1.3, -0.04, -1.3, -1.3], [-1, -1, -1, -1, -1]])
    for row, probabilities in enumerate(log10_probs):
        unnormalized = baseline_logits[row].copy()
        unnormalized[3:8] += weight * log(10) * (probabilities + 1)
        expected = baseline_logits[row].copy()
        expected[3:] = (unnormalized[3:] - np.logaddexp.reduce(unnormalized[3:])
                        + np.logaddexp.reduce(baseline_logits[row, 3:]))
        np.testing.assert_allclose(fused_logits[row], expected, rtol=1e-6, atol=1e-6)
    baseline_logprob = baseline_logits - np.logaddexp.reduce(baseline_logits, axis=1, keepdims=True)
    fused_logprob = fused_logits - np.logaddexp.reduce(fused_logits, axis=1, keepdims=True)
    np.testing.assert_allclose(fused_logprob[:, :3], baseline_logprob[:, :3], rtol=1e-6, atol=1e-6)
    assert fused_logits[1].argmax() == 7 and fused_logits[2].argmax() == 5
    assert fused_logprob[1, 7] > baseline_logprob[1, 7]
