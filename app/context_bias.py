"""Compile bounded subword phrase rewards and failure transitions."""
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

EMPTY_PREFIX_SCALE = 0.35
PARTIAL_REWARD_SCALE = 0.30
HASH_MODULUS = 1 << 40


@dataclass
class ContextState:
    children: dict[int, tuple[int, ...]] = field(default_factory=dict)
    fail: tuple[int, ...] = ()
    pending: float = 0.0
    complete: float = 0.0


class ContextFst:
    def __init__(self, phrases: dict[tuple[int, ...], tuple[int, float]], boundaries: set[int]):
        self.states = {(): ContextState()}
        self.boundaries = boundaries
        for phrase, (trigger_length, reward) in phrases.items():
            for depth, token in enumerate(phrase, 1):
                history = phrase[:depth]
                self.states[history[:-1]].children[token] = history
                state = self.states.setdefault(history, ContextState())
                if depth == len(phrase):
                    state.complete = max(state.complete, reward)
                elif depth > trigger_length:
                    preview = PARTIAL_REWARD_SCALE * reward * (depth - trigger_length) / (len(phrase) - trigger_length)
                    state.pending = max(state.pending, preview)

        for history in sorted(self.states, key=len)[1:]:
            state = self.states[history]
            if len(history) > 1:
                parent = self.states[history[:-1]]
                state.fail = self.advance(parent.fail, history[-1])
            fallback = self.states[state.fail]
            state.complete = max(state.complete, fallback.complete)
            state.pending = max(state.pending, fallback.pending, state.complete)

    def advance(self, history: tuple[int, ...], token: int) -> tuple[int, ...]:
        while history and token not in self.states[history].children:
            history = self.states[history].fail
        return self.states[history].children.get(token, ())

    def compile(self, vocab_size: int, acoustic_context: int) -> dict[str, np.ndarray]:
        length = max(map(len, self.states))
        if length * vocab_size * HASH_MODULUS >= np.iinfo(np.int64).max:
            raise ValueError("회의 용어 또는 예문의 길이가 너무 깁니다.")

        # Confirm the full suffix after the lookup, including for unseen inputs that hash to an existing key.
        for base in range(vocab_size | 1, (vocab_size | 1) + 64, 2):
            keyed = {}
            for history in self.states:
                fingerprint = 0
                for token in history:
                    fingerprint = (fingerprint * base + token) % HASH_MODULUS
                keyed[len(history) * HASH_MODULUS + fingerprint] = history
            if len(keyed) == len(self.states):
                break
        else:
            raise ValueError("회의 용어를 구분하는 데 필요한 문맥 키를 만들지 못했습니다.")
        keys = sorted(keyed)
        history_width = max(length, acoustic_context)
        contexts = np.full((len(keys), history_width), -1, dtype=np.int64)
        coefficients = np.zeros((history_width, length), dtype=np.int64)
        for n in range(1, length + 1):
            coefficients[-n:, n - 1] = [pow(base, position, HASH_MODULUS) for position in reversed(range(n))]

        offsets, indices, updates = [0], [], []
        pending, completions = [], []
        for row, key in enumerate(keys):
            history = keyed[key]
            if history:
                contexts[row, -len(history):] = history
            state = self.states[history]
            pending.append(state.pending)
            completions.append(state.complete)
            outgoing = {}
            while True:
                for token, next_state in state.children.items():
                    outgoing.setdefault(token, self.states[next_state].pending)
                if not history:
                    break
                history = state.fail
                state = self.states[history]
            for token, reward in outgoing.items():
                if reward:
                    indices.append(token)
                    updates.append(reward)
            offsets.append(len(indices))

        boundary = np.zeros(vocab_size, dtype=np.float32)
        boundary[list(self.boundaries)] = 1
        return {
            "keys": np.asarray(keys, dtype=np.int64),
            "histories": contexts,
            "coefficients": coefficients,
            "length_keys": HASH_MODULUS * np.arange(1, length + 1, dtype=np.int64),
            "offsets": np.asarray(offsets, dtype=np.int64),
            "indices": np.asarray([*indices, 0], dtype=np.int64),
            "updates": np.asarray([*updates, 0], dtype=np.float32),
            "pending": np.asarray(pending, dtype=np.float32),
            "completions": np.asarray(completions, dtype=np.float32),
            "boundary": boundary,
        }


def contextual_phrases(terms, examples, boundaries, word_starts, kenlm, vocab_size, order, weight):
    """Prefer terms after prefixes seen in the supplied text; keep weaker standalone variants."""
    by_initial = defaultdict(set)
    for term in terms:
        by_initial[term[0]].add(term)

    variants = {term: 0 for term in terms}
    for example in examples:
        for start, token in enumerate(example):
            for term in by_initial.get(token, ()):
                end = start + len(term)
                if example[start:end] != term or (end < len(example) and example[end] not in boundaries):
                    continue
                first = max(0, start - order + 1)
                for pos in range(first, start):
                    if example[pos] in word_starts and 2 not in example[pos:start]:
                        phrase = example[pos:start] + term
                        variants[phrase] = max(variants.get(phrase, 0), start - pos)
                        break

    rows = {int(key): index for index, key in enumerate(kenlm["keys"])}
    patterns = {}
    for phrase, trigger in variants.items():
        gains = []
        for pos in range(trigger, len(phrase)):
            token = phrase[pos]
            gain = 0.0
            for start in range(max(0, pos - order + 1), pos):
                key = 1
                for previous in phrase[start:pos]:
                    key = key * vocab_size + previous
                row = rows.get(key)
                if row is not None:
                    lo, hi = kenlm["offsets"][row:row + 2]
                    entries = kenlm["updates"][lo:hi]
                    match = kenlm["indices"][lo:hi] == token
                    gain = float(kenlm["context_bias"][row] + entries[match].sum())
                    break
            gains.append(max(0.0, gain))
        reward = weight * (1.5 + min(0.75, sum(gains) / len(gains)))
        patterns[phrase] = (trigger, reward if trigger else reward * EMPTY_PREFIX_SCALE)
    return patterns
