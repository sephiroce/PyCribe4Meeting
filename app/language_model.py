"""Fuse contextual subword transitions into Zipformer's lexical scores."""
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path
import unicodedata

import numpy as np

from app.context_bias import HASH_MODULUS, ContextFst, contextual_phrases
from app.kenlm import arpa_tables, train_ngram

KOREAN_POSTPOSITIONS = {"은", "는", "이", "가", "을", "를", "의", "에", "에서", "에게", "께", "과", "와", "으로", "로", "도", "만"}
MAX_BACKGROUND_LOG_LOSS = 0.18


@dataclass(frozen=True)
class ContextCorpus:
    text: str
    terms: tuple[tuple[int, ...], ...]
    examples: tuple[tuple[int, ...], ...]
    boundaries: set[int]
    word_starts: set[int]
    tokenizer: str
    skipped: int

def read_corpus_file(path: Path) -> str:
    text = path.read_text(encoding="utf-8-sig")
    corpus_lines(text, strict_json=path.suffix.lower() == ".json")
    return text


def corpus_lines(text: str, *, strict_json: bool = False) -> list[str]:
    text = text.strip().lstrip("\ufeff").lstrip()
    plain_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not strict_json and not text.startswith(("{", "[", '"')):
        return plain_lines
    try:
        values = [json.loads(text)]
    except ValueError as exc:
        # Plain notes can start with a bracketed heading such as [회의 안건].
        if not strict_json:
            heading = plain_lines[0]
            if text.startswith('"') or (heading.startswith("[") and heading.endswith("]")
                                        and heading[1:-1].lstrip()[:1].isalpha()):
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


def tokenized_corpus(tokens_path: Path, text: str, vocab_size: int, *,
                     tokenizer_path: Path | None = None) -> ContextCorpus:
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

    def encode(word):
        return encode_pieces(word, pieces, max_piece)

    tokenizer_name = "tokens.txt 분절"
    if tokenizer_path is not None:
        from sentencepiece import SentencePieceProcessor

        tokenizer = SentencePieceProcessor(model_proto=tokenizer_path.read_bytes())
        # Map by piece because SentencePiece and Sherpa special IDs can differ.
        token_ids = [pieces.get(tokenizer.id_to_piece(i), 2) for i in range(tokenizer.vocab_size())]

        def encode(word):
            return [token_ids[i] for i in tokenizer.encode(word, out_type=int)]

        tokenizer_name = "공식 SentencePiece"

    def tokenize(line):
        words = []
        skipped = 0
        for word in line.split():
            tokens = encode(word)
            if not tokens or 2 in tokens:
                if not words or words[-1] != 2:
                    words.append(2)
                skipped += 1
            else:
                words.extend(tokens)
        return tuple(words), skipped

    lines = corpus_lines(text)
    source = text.strip().lstrip("\ufeff").lstrip()
    fields = json.loads(source) if source.startswith("{") else {}
    explicit = bool(fields.get("terms"))
    term_lines = corpus_lines(json.dumps(fields["terms"], ensure_ascii=False)) if explicit else lines
    examples = []
    skipped = 0
    for line in lines:
        words, missing = tokenize(line)
        skipped += missing
        if any(word != 2 for word in words):
            examples.append(words)
    terms = []
    for line in term_lines:
        tokens, _ = tokenize(line)
        if explicit:
            if tokens and 2 not in tokens:
                terms.append(tokens)
        else:
            terms.extend(tuple(part) for encodable, part in groupby(tokens, key=lambda token: token != 2) if encodable)
    if not terms:
        raise ValueError("Zipformer 토큰으로 표현할 수 있는 보정 용어나 구절을 입력하세요.")
    kenlm_input = "\n".join(" ".join(str(token) if token != 2 else "gap" for token in line) for line in examples)
    word_starts = {index for piece, index in pieces.items() if piece.startswith("▁")}
    boundaries = {index for piece, index in pieces.items()
                  if piece.startswith("▁") or piece in KOREAN_POSTPOSITIONS
                  or all(unicodedata.category(char).startswith("P") for char in piece)}
    return ContextCorpus(kenlm_input + "\n", tuple(dict.fromkeys(terms)), tuple(examples), boundaries,
                         word_starts, tokenizer_name, skipped)


def build_adapted_models(decoder_path: Path, joiner_path: Path, tokens_path: Path, text: str,
                         weight: float, output: Path, *, tokenizer_path: Path | None = None,
                         order: int = 2, report=lambda _: None, notify=None) -> tuple[Path, Path]:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    decoder = onnx.load(decoder_path)
    joiner = onnx.load(joiner_path)
    decoder_in = decoder.graph.input[0]
    decoder_out = decoder.graph.output[0]
    joiner_in = joiner.graph.input[1]
    joiner_out = joiner.graph.output[0]
    width = joiner_in.type.tensor_type.shape.dim[1].dim_value
    acoustic_context = decoder_in.type.tensor_type.shape.dim[1].dim_value
    vocab_size = joiner_out.type.tensor_type.shape.dim[1].dim_value
    decoder_opset, joiner_opset = (next(op.version for op in model.opset_import if not op.domain)
                                  for model in (decoder, joiner))
    if (width <= 0 or acoustic_context <= 0 or vocab_size <= 3 or width != decoder_out.type.tensor_type.shape.dim[1].dim_value
            or min(decoder_opset, joiner_opset) < 13):
        raise ValueError("언어 모델을 적용할 수 있는 Zipformer ONNX 형식이 필요합니다.")
    corpus = tokenized_corpus(tokens_path, text, vocab_size, tokenizer_path=tokenizer_path)
    trained = train_ngram(corpus.text, order, output)
    lm_scores = arpa_tables(trained.arpa, vocab_size, order, 1.0)
    phrases = contextual_phrases(corpus.terms, corpus.examples, corpus.boundaries, corpus.word_starts,
                                 lm_scores, vocab_size, order, weight)
    scores = ContextFst(phrases, corpus.boundaries).compile(vocab_size, acoustic_context)
    if len(scores["keys"]) > 2**24:
        raise ValueError("Zipformer에 결합하기에는 KenLM 문맥이 너무 많습니다. 입력을 줄이세요.")

    def initializer(graph, name, value):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))

    node = helper.make_node
    dgraph = decoder.graph
    history_size = scores["histories"].shape[1]
    acoustic_input = decoder_in.name
    decoder_in.name = "meeting_history"
    decoder_in.type.tensor_type.shape.dim[1].dim_value = history_size
    metadata = {entry.key: entry.value for entry in decoder.metadata_props}
    helper.set_model_props(decoder, {**metadata, "context_size": str(history_size)})
    for name, value in (("meeting_acoustic_start", [history_size - acoustic_context]),
                        ("meeting_history_end", [history_size]), ("meeting_axis", [1]), ("meeting_suffix_axis", [2]),
                        ("meeting_zero", 0), ("meeting_one", 1), ("meeting_keys", scores["keys"]),
                        ("meeting_last_row", len(scores["keys"]) - 1), ("meeting_hash_size", HASH_MODULUS),
                        ("meeting_histories", scores["histories"]), ("meeting_coefficients", scores["coefficients"]),
                        ("meeting_prefixes", scores["length_keys"])):
        initializer(dgraph, name, np.asarray(value, dtype=np.int64))
    dgraph.node.insert(0, node("Slice", [decoder_in.name, "meeting_acoustic_start", "meeting_history_end", "meeting_axis"],
                              [acoustic_input]))
    reduce_inputs = ["meeting_axis"] if decoder_opset >= 18 else []
    reduce_attrs = {} if reduce_inputs else {"axes": [1]}
    suffix_inputs = ["meeting_suffix_axis"] if decoder_opset >= 18 else []
    suffix_attrs = {} if suffix_inputs else {"axes": [2]}
    dgraph.node.extend([
        node("Less", [decoder_in.name, "meeting_zero"], ["meeting_padding"]),
        node("Where", ["meeting_padding", "meeting_one", decoder_in.name], ["meeting_token_ids"]),
        node("MatMul", ["meeting_token_ids", "meeting_coefficients"], ["meeting_suffix_codes"]),
        node("Mod", ["meeting_suffix_codes", "meeting_hash_size"], ["meeting_suffix_hashes"]),
        node("Add", ["meeting_suffix_hashes", "meeting_prefixes"], ["meeting_suffix_keys"]),
        node("Mul", ["meeting_suffix_keys", "meeting_zero"], ["meeting_lower_0"]),
    ])
    # Binary search all suffixes and select the longest matching FST state.
    lower = "meeting_lower_0"
    for power in reversed(range((len(scores["keys"]) - 1).bit_length())):
        step = "meeting_step_" + str(power)
        initializer(dgraph, step, np.asarray(1 << power, dtype=np.int64))
        trial, index, key, accepted, updated = (f"meeting_{name}_{power}" for name in
                                                ("trial", "index", "key", "accepted", "lower_next"))
        dgraph.node.extend([
            node("Add", [lower, step], [trial]),
            node("Clip", [trial, "meeting_zero", "meeting_last_row"], [index]),
            node("Gather", ["meeting_keys", index], [key]),
            node("Greater", [key, "meeting_suffix_keys"], [accepted]),
            node("Where", [accepted, lower, index], [updated]),
        ])
        lower = updated
    dgraph.node.extend([
        node("Gather", ["meeting_keys", lower], ["meeting_found_keys"]),
        node("Equal", ["meeting_found_keys", "meeting_suffix_keys"], ["meeting_key_match"]),
        node("Gather", ["meeting_histories", lower], ["meeting_found_histories"]),
        node("Unsqueeze", [decoder_in.name, "meeting_axis"], ["meeting_spoken_history"]),
        node("Equal", ["meeting_found_histories", "meeting_spoken_history"], ["meeting_token_match"]),
        node("Less", ["meeting_found_histories", "meeting_zero"], ["meeting_stored_padding"]),
        node("Or", ["meeting_token_match", "meeting_stored_padding"], ["meeting_token_or_padding"]),
        node("Cast", ["meeting_token_or_padding"], ["meeting_numeric_match"], to=TensorProto.INT64),
        node("ReduceMin", ["meeting_numeric_match", *suffix_inputs], ["meeting_all_tokens"], keepdims=0,
             **suffix_attrs),
        node("Cast", ["meeting_all_tokens"], ["meeting_history_match"], to=TensorProto.BOOL),
        node("And", ["meeting_key_match", "meeting_history_match"], ["meeting_exact"]),
        node("Where", ["meeting_exact", lower, "meeting_zero"], ["meeting_suffix_rows"]),
        node("ReduceMax", ["meeting_suffix_rows", *reduce_inputs], ["meeting_context_row"], **reduce_attrs),
        node("Cast", ["meeting_context_row"], ["meeting_context_float"], to=TensorProto.FLOAT),
        node("Concat", [decoder_out.name, "meeting_context_float"], ["meeting_decoder_out"], axis=1),
    ])
    decoder_out.name = "meeting_decoder_out"
    decoder_out.type.tensor_type.shape.dim[1].dim_value = width + 1

    jgraph = joiner.graph
    original_input, original_logits = joiner_in.name, joiner_out.name
    joiner_in.name = "meeting_decoder_in"
    joiner_in.type.tensor_type.shape.dim[1].dim_value = width + 1
    for name in ("offsets", "pending", "completions", "boundary", "indices", "updates"):
        initializer(jgraph, f"meeting_{name}", scores[name])
    for name, value in (("meeting_full_strength", 1.0), ("meeting_epsilon", 1e-6),
                        ("meeting_loss_limit", MAX_BACKGROUND_LOG_LOSS * weight)):
        initializer(jgraph, name, np.asarray(value, dtype=np.float32))
    for name, value in (
        ("meeting_zero", [0]), ("meeting_width", [width]), ("meeting_axis", [1]), ("meeting_batch_axis", [0]),
        ("meeting_row_column", [width]), ("meeting_low", 0), ("meeting_one", 1),
        ("meeting_padding_index", len(scores["indices"]) - 1), ("meeting_vocab", vocab_size),
        ("meeting_words_begin", [3]), ("meeting_vocab_end", [vocab_size]),
    ):
        initializer(jgraph, name, np.array(value, dtype=np.int64))
    jgraph.node.insert(0, node("Slice", [joiner_in.name, "meeting_zero", "meeting_width", "meeting_axis"], [original_input]))
    axis_input = ["meeting_axis"] if joiner_opset >= 18 else []
    axis_attribute = {} if axis_input else {"axes": [1]}
    jgraph.node.extend([
        node("Gather", [joiner_in.name, "meeting_row_column"], ["meeting_row_float"], axis=1),
        node("Cast", ["meeting_row_float"], ["meeting_row"], to=TensorProto.INT64),
        node("Gather", ["meeting_offsets", "meeting_row"], ["meeting_first"]),
        node("Add", ["meeting_row", "meeting_one"], ["meeting_next_row"]),
        node("Gather", ["meeting_offsets", "meeting_next_row"], ["meeting_end"]),
        node("Sub", ["meeting_end", "meeting_first"], ["meeting_lengths"]),
        node("ReduceMax", ["meeting_lengths"], ["meeting_max_length"], keepdims=0),
        node("Range", ["meeting_low", "meeting_max_length", "meeting_one"], ["meeting_slots"]),
        node("Add", ["meeting_first", "meeting_slots"], ["meeting_positions"]),
        node("Less", ["meeting_positions", "meeting_end"], ["meeting_valid"]),
        node("Where", ["meeting_valid", "meeting_positions", "meeting_padding_index"], ["meeting_sparse_positions"]),
        node("Gather", ["meeting_indices", "meeting_sparse_positions"], ["meeting_sparse_tokens"]),
        node("Add", ["meeting_vocab", "meeting_slots"], ["meeting_scratch_tokens"]),
        node("Where", ["meeting_valid", "meeting_sparse_tokens", "meeting_scratch_tokens"], ["meeting_followers"]),
        node("Gather", ["meeting_updates", "meeting_sparse_positions"], ["meeting_delta"]),
        node("Gather", ["meeting_pending", "meeting_row"], ["meeting_refund"]),
        node("Gather", ["meeting_completions", "meeting_row"], ["meeting_complete"]),
        node("Mul", ["meeting_complete", "meeting_boundary"], ["meeting_confirmed"]),
        node("Shape", [original_logits], ["meeting_shape"]),
        node("Add", ["meeting_vocab", "meeting_max_length"], ["meeting_padded_vocab"]),
        node("Gather", ["meeting_shape", "meeting_batch_axis"], ["meeting_batch"]),
        node("Reshape", ["meeting_padded_vocab", "meeting_axis"], ["meeting_padded_width"]),
        node("Concat", ["meeting_batch", "meeting_padded_width"], ["meeting_padded_shape"], axis=0),
        node("ConstantOfShape", ["meeting_padded_shape"], ["meeting_zeros"]),
        node("ScatterElements", ["meeting_zeros", "meeting_followers", "meeting_delta"], ["meeting_padded_lm"], axis=1),
        node("Slice", ["meeting_padded_lm", "meeting_zero", "meeting_vocab_end", "meeting_axis"], ["meeting_observed_lm"]),
        node("Add", ["meeting_confirmed", "meeting_observed_lm"], ["meeting_positive_score"]),
        node("Sub", ["meeting_positive_score", "meeting_refund"], ["meeting_transition_score"]),
        node("Slice", [original_logits, "meeting_zero", "meeting_words_begin", "meeting_axis"], ["meeting_special"]),
        node("Slice", [original_logits, "meeting_words_begin", "meeting_vocab_end", "meeting_axis"], ["meeting_am_words"]),
        node("Slice", ["meeting_positive_score", "meeting_words_begin", "meeting_vocab_end", "meeting_axis"],
             ["meeting_positive_words"]),
        node("Add", ["meeting_am_words", "meeting_positive_words"], ["meeting_uncapped_words"]),
        node("ReduceLogSumExp", ["meeting_am_words", *axis_input], ["meeting_am_mass"], **axis_attribute),
        node("ReduceLogSumExp", ["meeting_uncapped_words", *axis_input], ["meeting_uncapped_mass"], **axis_attribute),
        node("Sub", ["meeting_uncapped_mass", "meeting_am_mass"], ["meeting_background_loss"]),
        node("Max", ["meeting_background_loss", "meeting_epsilon"], ["meeting_safe_loss"]),
        node("Div", ["meeting_loss_limit", "meeting_safe_loss"], ["meeting_allowed_strength"]),
        node("Min", ["meeting_allowed_strength", "meeting_full_strength"], ["meeting_strength"]),
        # The log normalizer is convex in strength, so scaling this way caps background loss.
        node("Slice", ["meeting_transition_score", "meeting_words_begin", "meeting_vocab_end", "meeting_axis"],
             ["meeting_transition_words"]),
        node("Mul", ["meeting_transition_words", "meeting_strength"], ["meeting_scaled_score"]),
        node("Add", ["meeting_am_words", "meeting_scaled_score"], ["meeting_biased_words"]),
        # Preserve blank, UNK and total lexical probability before Sherpa's LogSoftmax.
        node("ReduceLogSumExp", ["meeting_biased_words", *axis_input], ["meeting_biased_mass"], **axis_attribute),
        node("Sub", ["meeting_am_mass", "meeting_biased_mass"], ["meeting_mass_correction"]),
        node("Add", ["meeting_biased_words", "meeting_mass_correction"], ["meeting_fused_words"]),
        node("Concat", ["meeting_special", "meeting_fused_words"], ["meeting_fused_logits"], axis=1),
    ])
    joiner_out.name = "meeting_fused_logits"
    outputs = (output / "decoder.onnx", output / "joiner.onnx")
    for model, path in zip((decoder, joiner), outputs):
        onnx.checker.check_model(model)
        onnx.save(model, path)
    skipped_message = f" · 분절할 수 없는 단어 {corpus.skipped}개 제외" if corpus.skipped else ""
    if trained.warning:
        (notify or report)(trained.warning)
    report(f"문맥 FST · {trained.smoothing} {order}-gram · {corpus.tokenizer}{skipped_message}")
    return outputs
