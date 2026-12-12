from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from app.language_model import bigram_scores, build_adapted_models, corpus_lines, read_corpus_file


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
    warnings = []
    base, indices, updates = bigram_scores(token_file, "회의를 𠮷 시작", 7, 0.15, report=warnings.append)
    dense = np.zeros((7, 7))
    np.put_along_axis(dense, indices, updates, axis=1)
    assert dense[3, 4] > 0
    assert dense[4, 5] == dense[0, 5] == 0
    assert base[6] == 0  # Known to Zipformer, absent from the meeting vocabulary.
    assert np.all(base[:3] == 0) and np.all(dense[:, :3] == 0)
    assert "1개 제외" in warnings[0]
    with pytest.raises(ValueError, match="표현할 수 있는"):
        bigram_scores(token_file, "𠮷", 7, 0.15)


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
    warnings = []
    _, indices, updates = bigram_scores(token_file, "김민수 𠮷 안건", len(pieces) + 3, 0.15,
                                        tokenizer_path=tokenizer, report=warnings.append)
    first = pieces.index(processor.encode("김민수", out_type=str)[0]) + 3
    assert updates[0, np.where(indices[0] == first)[0][0]] > 0
    assert "SentencePiece" in warnings[0] and "1개 제외" in warnings[0]


@pytest.mark.parametrize("opset_version", [13, 18])
def test_adapted_joiner_adds_bigram_log_scores_before_decoding(tmp_path: Path, opset_version):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    token_file = tmp_path / "tokens.txt"
    token_file.write_text("<blk> 0\n<sos/eos> 1\n<unk> 2\n▁회의 3\n를 4\n▁시작 5\n▁일정 6\n", encoding="utf-8")
    corpus = '["회의를 시작", "회의를 시작", "일정"]'
    weight = 0.15
    decoder = tmp_path / "orig-decoder.onnx"
    joiner = tmp_path / "orig-joiner.onnx"

    y = helper.make_tensor_value_info("y", TensorProto.INT64, ["N", 2])
    vector = helper.make_tensor_value_info("decoder_out", TensorProto.FLOAT, ["N", 2])
    encoder = helper.make_tensor_value_info("encoder_out", TensorProto.FLOAT, ["N", 2])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", 7])
    opset = [helper.make_opsetid("", opset_version)]
    onnx.save(helper.make_model(helper.make_graph([
        helper.make_node("Cast", ["y"], ["decoder_out"], to=TensorProto.FLOAT),
    ], "decoder", [y], [vector]), opset_imports=opset), decoder)
    onnx.save(helper.make_model(helper.make_graph([
        helper.make_node("Add", ["encoder_out", "decoder_out"], ["joint"]),
        helper.make_node("MatMul", ["joint", "weights"], ["logits"]),
    ], "joiner", [encoder, vector], [logits], [numpy_helper.from_array(np.ones((2, 7), dtype=np.float32), "weights")]),
        opset_imports=opset), joiner)

    working = tmp_path / "adapted"
    working.mkdir()
    original = [decoder.read_bytes(), joiner.read_bytes()]
    adapted_decoder, adapted_joiner = build_adapted_models(decoder, joiner, token_file, corpus, weight, working)
    assert original == [decoder.read_bytes(), joiner.read_bytes()]
    contexts = np.array([[-1, 0], [0, 3], [3, 4]], dtype=np.int64)
    encoder_batch = np.zeros((len(contexts), 2), dtype=np.float32)
    plain_decoder_out, = ReferenceEvaluator(str(decoder)).run(None, {"y": contexts})
    adapted_decoder_out, = ReferenceEvaluator(str(adapted_decoder)).run(None, {"y": contexts})
    baseline_logits, = ReferenceEvaluator(str(joiner)).run(None, {
        "encoder_out": encoder_batch, "decoder_out": plain_decoder_out,
    })
    fused_logits, = ReferenceEvaluator(str(adapted_joiner)).run(None, {
        "encoder_out": encoder_batch, "meeting_decoder_in": adapted_decoder_out,
    })
    base, indices, updates = bigram_scores(token_file, corpus, 7, weight)
    for row, previous in enumerate(contexts[:, -1]):
        unnormalized = baseline_logits[row] + base
        unnormalized[indices[previous]] += updates[previous]
        expected = baseline_logits[row].copy()
        expected[3:] = (unnormalized[3:] - np.logaddexp.reduce(unnormalized[3:])
                        + np.logaddexp.reduce(baseline_logits[row, 3:]))
        np.testing.assert_allclose(fused_logits[row], expected, rtol=1e-6, atol=1e-6)
    baseline_logprob = baseline_logits - np.logaddexp.reduce(baseline_logits, axis=1, keepdims=True)
    fused_logprob = fused_logits - np.logaddexp.reduce(fused_logits, axis=1, keepdims=True)
    np.testing.assert_allclose(fused_logprob[:, :3], baseline_logprob[:, :3], rtol=1e-6, atol=1e-6)
    assert fused_logits[1].argmax() == 4  # Following ▁회의, 를 wins the token ranking.
    assert fused_logprob[1, 4] > baseline_logprob[1, 4]
