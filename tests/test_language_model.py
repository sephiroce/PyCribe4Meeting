from pathlib import Path

import numpy as np
import pytest

from app.language_model import bigram_scores, build_adapted_models, corpus_lines


def test_corpus_lines_accepts_text_and_json():
    assert corpus_lines("회의 일정\n프로젝트 진행") == ["회의 일정", "프로젝트 진행"]
    assert corpus_lines("[회의 안건]\n프로젝트 진행") == ["[회의 안건]", "프로젝트 진행"]
    assert corpus_lines('{"terms":["회의"],"examples":[{"text":"진행 상황"}]}') == ["회의", "진행 상황"]
    with pytest.raises(ValueError, match="JSON 형식"):
        corpus_lines('{"terms": ["회의"}')
    with pytest.raises(ValueError, match="문자열"):
        corpus_lines('{"id": 23}')


def test_adapted_joiner_adds_bigram_log_scores_before_decoding(tmp_path: Path):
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
    opset = [helper.make_opsetid("", 13)]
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
    base, mask, offsets, indices, updates = bigram_scores(token_file, corpus, 7, weight)
    for row, previous in enumerate(contexts[:, -1]):
        expected = baseline_logits[row] + base + offsets[previous] * mask
        expected[indices[previous]] += updates[previous]
        np.testing.assert_allclose(fused_logits[row], expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(fused_logits[:, :3], baseline_logits[:, :3])
    assert fused_logits[1].argmax() == 4  # Following ▁회의, 를 wins the token ranking.
