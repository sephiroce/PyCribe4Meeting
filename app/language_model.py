"""Train a small token bigram LM and add its scores to Zipformer's joiner."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata

import numpy as np


def corpus_lines(text: str) -> list[str]:
    text = text.strip().lstrip("\ufeff").lstrip()
    plain_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not text.startswith(("{", "[")):
        return plain_lines
    try:
        values = [json.loads(text)]
    except ValueError as exc:
        # Plain notes can start with a bracketed heading such as [회의 안건].
        heading = plain_lines[0]
        if heading.startswith("[") and heading.endswith("]") and heading[1:-1].lstrip()[:1].isalpha():
            return plain_lines
        raise ValueError(f"JSON 형식을 확인하세요 · {exc}") from exc
    lines = []
    while values:
        value = values.pop()
        if isinstance(value, str):
            lines.extend(line.strip() for line in value.splitlines() if line.strip())
        elif isinstance(value, dict):
            values.extend(reversed(list(value.values())))
        elif isinstance(value, list):
            values.extend(reversed(value))
    if not lines:
        raise ValueError("JSON에 학습할 문장이나 용어를 문자열로 넣으세요.")
    return lines


def encode_pieces(line: str, pieces: dict[str, int], max_piece: int) -> list[int]:
    """Use the published tokens, preferring known and longer subword pieces."""
    text = "▁" + "▁".join(unicodedata.normalize("NFKC", line).split())
    size = len(text)
    cost = [(0, 0, 0)] * (size + 1)
    next_piece = [(2, position + 1) for position in range(size)]
    for start in range(size - 1, -1, -1):
        misses, count, rank = cost[start + 1]
        best = (misses + 1, count + 1, rank)
        for end in range(start + 1, min(size, start + max_piece) + 1):
            token = pieces.get(text[start:end])
            if token is not None:
                misses, count, rank = cost[end]
                candidate = (misses, count + 1, rank + token)
                if candidate < best:
                    best = candidate
                    next_piece[start] = (token, end)
        cost[start] = best
    tokens = []
    cursor = 0
    while cursor < size:
        token, cursor = next_piece[cursor]
        tokens.append(token)
    return tokens


def bigram_scores(tokens_path: Path, text: str, vocab_size: int, weight: float):
    vocabulary = {}
    for line in tokens_path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            piece, index = line.rsplit(maxsplit=1)
            vocabulary[piece] = int(index)
    if tuple(vocabulary.get(key) for key in ("<blk>", "<sos/eos>", "<unk>")) != (0, 1, 2) or (
        set(vocabulary.values()) != set(range(vocab_size))
    ):
        raise ValueError("언어 모델에는 Zipformer와 일치하는 tokens.txt가 필요합니다.")
    pieces = {piece: index for piece, index in vocabulary.items() if index >= 3}
    max_piece = max(map(len, pieces))
    unigram = np.ones(vocab_size, dtype=np.float64)
    unigram[:3] = 0
    bigrams = defaultdict(Counter)
    seen = 0
    for line in corpus_lines(text):
        previous = 0
        for token in encode_pieces(line, pieces, max_piece):
            if token == 2:
                previous = 0
                continue
            unigram[token] += 1
            bigrams[previous][token] += 1
            previous = token
            seen += 1
    if not seen:
        raise ValueError("입력한 텍스트에서 Zipformer 토큰을 찾지 못했습니다.")

    unigram /= unigram.sum()
    base = np.zeros(vocab_size, dtype=np.float32)
    base[3:] = weight * np.log(unigram[3:] * (vocab_size - 3))
    mask = np.ones(vocab_size, dtype=np.float32)
    mask[:3] = 0
    width = min(32, max(map(len, bigrams.values())))
    indices = np.tile(np.arange(width, dtype=np.int64), (vocab_size, 1))
    updates = np.zeros(indices.shape, dtype=np.float32)
    offsets = np.zeros((vocab_size, 1), dtype=np.float32)
    backoff = 32
    for previous, followers in bigrams.items():
        pairs = followers.most_common(width)
        used = {token for token, _ in pairs}
        fillers = (token for token in range(vocab_size) if token not in used)
        offsets[previous, 0] = weight * np.log(backoff / (backoff + sum(count for _, count in pairs)))
        for slot in range(width):
            if slot < len(pairs):
                token, count = pairs[slot]
                indices[previous, slot] = token
                updates[previous, slot] = weight * np.log1p(count / (backoff * unigram[token]))
            else:
                indices[previous, slot] = next(fillers)
    return base, mask, offsets, indices, updates


def build_adapted_models(decoder_path: Path, joiner_path: Path, tokens_path: Path, text: str,
                         weight: float, output: Path) -> tuple[Path, Path]:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    decoder = onnx.load(decoder_path)
    joiner = onnx.load(joiner_path)
    decoder_out = decoder.graph.output[0]
    joiner_in = joiner.graph.input[1]
    joiner_out = joiner.graph.output[0]
    width = joiner_in.type.tensor_type.shape.dim[1].dim_value
    vocab_size = joiner_out.type.tensor_type.shape.dim[1].dim_value
    if (width <= 0 or vocab_size <= 3 or width != decoder_out.type.tensor_type.shape.dim[1].dim_value
            or min(next(op.version for op in model.opset_import if not op.domain) for model in (decoder, joiner)) < 11):
        raise ValueError("언어 모델을 적용할 수 있는 Zipformer ONNX 형식이 필요합니다.")
    scores = bigram_scores(tokens_path, text, vocab_size, weight)

    def initializer(graph, name, value):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))

    node = helper.make_node
    dgraph = decoder.graph
    initializer(dgraph, "meeting_last_piece", np.array([-1], dtype=np.int64))
    dgraph.node.extend([
        node("Gather", [dgraph.input[0].name, "meeting_last_piece"], ["meeting_piece"], axis=1),
        node("Cast", ["meeting_piece"], ["meeting_piece_float"], to=TensorProto.FLOAT),
        node("Concat", [decoder_out.name, "meeting_piece_float"], ["meeting_decoder_out"], axis=1),
    ])
    decoder_out.name = "meeting_decoder_out"
    decoder_out.type.tensor_type.shape.dim[1].dim_value = width + 1

    jgraph = joiner.graph
    original_input, original_logits = joiner_in.name, joiner_out.name
    joiner_in.name = "meeting_decoder_in"
    joiner_in.type.tensor_type.shape.dim[1].dim_value = width + 1
    for name, value in zip(("meeting_base", "meeting_mask", "meeting_offsets", "meeting_indices", "meeting_updates"), scores):
        initializer(jgraph, name, value)
    for name, value in (
        ("meeting_zero", [0]), ("meeting_width", [width]), ("meeting_axis", [1]),
        ("meeting_piece_column", width), ("meeting_low", 0), ("meeting_high", vocab_size - 1),
    ):
        initializer(jgraph, name, np.array(value, dtype=np.int64))
    jgraph.node.insert(0, node("Slice", [joiner_in.name, "meeting_zero", "meeting_width", "meeting_axis"], [original_input]))
    jgraph.node.extend([
        node("Gather", [joiner_in.name, "meeting_piece_column"], ["meeting_previous_float"], axis=1),
        node("Cast", ["meeting_previous_float"], ["meeting_previous_raw"], to=TensorProto.INT64),
        node("Clip", ["meeting_previous_raw", "meeting_low", "meeting_high"], ["meeting_previous"]),
        node("Gather", ["meeting_offsets", "meeting_previous"], ["meeting_offset"], axis=0),
        node("Mul", ["meeting_offset", "meeting_mask"], ["meeting_backoff"]),
        node("Add", ["meeting_base", "meeting_backoff"], ["meeting_default_lm"]),
        node("Gather", ["meeting_indices", "meeting_previous"], ["meeting_followers"], axis=0),
        node("Gather", ["meeting_updates", "meeting_previous"], ["meeting_updates_for_previous"], axis=0),
        node("Shape", [original_logits], ["meeting_shape"]),
        node("ConstantOfShape", ["meeting_shape"], ["meeting_zeros"]),
        node("ScatterElements", ["meeting_zeros", "meeting_followers", "meeting_updates_for_previous"],
             ["meeting_observed_lm"], axis=1),
        node("Add", ["meeting_default_lm", "meeting_observed_lm"], ["meeting_log_lm"]),
        node("Add", [original_logits, "meeting_log_lm"], ["meeting_fused_logits"]),
    ])
    joiner_out.name = "meeting_fused_logits"
    outputs = (output / "decoder.onnx", output / "joiner.onnx")
    for model, path in zip((decoder, joiner), outputs):
        onnx.checker.check_model(model)
        onnx.save(model, path)
    return outputs
