"""Train with KenLM and compile its ARPA backoff probabilities for ONNX."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from math import isfinite, log, log10
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

LM_ORDERS = range(2, 7)
ROOT = Path(__file__).resolve().parents[1]
KENLM_DISCOUNTS = re.compile(r"(?m)^(\d+)\s+\d+(?:/\d+)?\s+D1=(\S+)\s+D2=(\S+)\s+D3\+=(\S+)")


@dataclass(frozen=True)
class NgramTraining:
    arpa: Path
    smoothing: str
    warning: str = ""


def find_lmplz() -> Path:
    name = "lmplz.exe" if sys.platform == "win32" else "lmplz"
    development = "windows-dist" if sys.platform == "win32" else "linux-build/bin"
    for directory in (ROOT / "tools" / "kenlm", ROOT / ".build" / "kenlm" / development):
        binary = directory / name
        if binary.is_file():
            return binary
    command = shutil.which(name)
    if command is None:
        raise FileNotFoundError("KenLM lmplz를 찾을 수 없습니다. 설치 EXE 또는 README의 소스 설치 방법을 확인하세요.")
    return Path(command).resolve()


def train_ngram(corpus: str, order: int, directory: Path) -> NgramTraining:
    if order not in LM_ORDERS:
        raise ValueError("KenLM N은 2~6이어야 합니다.")
    text = directory / "corpus.txt"
    arpa = directory / "meeting.arpa"
    # KenLM's Windows reader expects an ordinary file at EOF. Relative ASCII
    # names also work when the user's temporary directory contains Unicode.
    text.write_bytes(corpus.encode("ascii"))
    # Avoid a native abort while asking KenLM for its adjusted counts. Discard
    # the ARPA whenever the estimator had to substitute any discount.
    result = subprocess.run(
        [str(find_lmplz()), "-o", str(order), "-S", "64M", "-T", ".", "--discount_fallback",
         "--text", text.name, "--arpa", arpa.name],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        cwd=directory, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    diagnostics = result.stderr.decode("utf-8", errors="replace").strip()
    discount_error = "BadDiscountException" in diagnostics
    if result.returncode and not discount_error:
        detail = diagnostics.splitlines()[-1] if diagnostics else result.returncode
        raise ValueError(f"KenLM {order}-gram 학습 실패 · {detail}")
    reason = "조정 빈도 구간이 비어 있거나 할인 계수가 유효 범위를 벗어났습니다."
    if not discount_error and "Substituting fallback discounts for order" not in diagnostics:
        estimates = KENLM_DISCOUNTS.findall(diagnostics)
        if [int(row[0]) for row in estimates] == list(range(1, order + 1)):
            for gram, *values in estimates:
                discounts = tuple(map(float, values))
                # D3+ = 3 when the adjusted count-of-counts bin n4 is empty.
                if discounts[-1] >= 3:
                    reason = f"{gram}-gram의 D3+ 할인 계수가 경계값 3에 도달했습니다."
                    break
                if any(not isfinite(value) or not 0 <= value <= rank for rank, value in enumerate(discounts, 1)):
                    reason = f"{gram}-gram의 할인 계수가 유효 범위를 벗어났습니다."
                    break
            else:
                return NgramTraining(arpa, "KenLM Modified Kneser–Ney")
        else:
            reason = "KenLM의 차수별 할인 계수를 확인할 수 없었습니다."

    write_witten_bell(corpus, order, arpa)
    return NgramTraining(arpa, "Witten–Bell",
                         f"Modified Kneser–Ney 계수를 사용할 수 없습니다. {reason}\n"
                         f"Witten–Bell 방식으로 {order}-gram을 학습했습니다.")


def write_witten_bell(corpus: str, order: int, arpa: Path) -> None:
    """Write interpolated Witten–Bell with a uniform zeroth-order distribution."""
    observations = defaultdict(Counter)
    for line in corpus.splitlines():
        if not line.strip():
            continue
        sentence = ("<s>", *line.split(), "</s>")
        for pos in range(1, len(sentence)):
            for start in range(max(0, pos - order + 1), pos + 1):
                observations[sentence[start:pos]][sentence[pos]] += 1
    if not observations:
        raise ValueError("언어 모델을 학습할 토큰이 없습니다.")

    uniform = 1 / (len(observations[()]) + 1)  # Include <unk>, exclude <s> as a prediction.
    stats = {}
    sections = [[] for _ in range(order)]
    sections[0].extend((("<s>",), ("<unk>",)))
    for history, followers in observations.items():
        types = len(followers)
        denominator = followers.total() + types
        stats[history] = (denominator, types / denominator)
        sections[len(history)].extend((*history, token) for token in followers)

    @cache
    def probability(history: tuple[str, ...], token: str) -> float:
        prior = probability(history[1:], token) if history else uniform
        if history not in stats:
            return prior
        denominator, backoff = stats[history]
        return observations[history][token] / denominator + backoff * prior

    with arpa.open("w", encoding="ascii", newline="\n") as output:
        output.write("\\data\\\n")
        for n, entries in enumerate(sections, 1):
            output.write(f"ngram {n}={len(entries)}\n")
        for n, entries in enumerate(sections, 1):
            output.write(f"\n\\{n}-grams:\n")
            for entry in sorted(entries):
                logprob = -99.0 if entry == ("<s>",) else log10(probability(entry[:-1], entry[-1]))
                suffix = f"\t{log10(stats[entry][1]):.9g}" if entry in stats else ""
                output.write(f"{logprob:.9g}\t{' '.join(entry)}{suffix}\n")
        output.write("\n\\end\\\n")


def arpa_tables(arpa: Path, vocab_size: int, order: int, weight: float) -> dict[str, np.ndarray]:
    unigrams = {}
    continuations = defaultdict(dict)
    backoff = {}
    section = 0
    scale = weight * log(10)
    with arpa.open(encoding="ascii") as content:
        for line in content:
            line = line.strip()
            if line.endswith("-grams:"):
                section = int(line.removeprefix("\\").removesuffix("-grams:"))
                continue
            if not section or not line or line.startswith("\\"):
                continue
            score, *fields = line.split()
            words = fields[:section]
            if not all(word.isdecimal() or word == "<s>" for word in words):
                continue  # EOS, UNK and the boundary after an unencodable word.
            tokens = tuple(0 if word == "<s>" else int(word) for word in words)
            if any(token != 0 and not 3 <= token < vocab_size for token in tokens):
                raise ValueError("KenLM 토큰이 Zipformer 어휘와 일치하지 않습니다.")
            if tokens[-1] != 0:
                if section == 1:
                    unigrams[tokens[0]] = float(score)
                else:
                    continuations[tokens[:-1]][tokens[-1]] = float(score)
            if section < order and len(fields) == section + 1:
                backoff[tokens] = float(fields[-1])
    if not unigrams:
        raise ValueError("KenLM에서 사용할 수 있는 Zipformer 토큰을 찾지 못했습니다.")
    if 2 * vocab_size ** (order - 1) > np.iinfo(np.int64).max:
        raise ValueError("Zipformer 어휘가 이 N을 사용하기에 너무 큽니다.")

    base = np.zeros(vocab_size, dtype=np.float32)
    known = np.zeros(vocab_size, dtype=np.float32)
    lexical_mass = np.logaddexp.reduce([value * log(10) for value in unigrams.values()])
    for token, probability in unigrams.items():
        known[token] = 1
        base[token] = probability * scale + weight * (log(len(unigrams)) - lexical_mass)

    keys, offsets, context_bias = [0], [0, 0], [0.0]
    indices, updates = [], []
    rows = {(): (0.0, {})}
    for history in sorted(backoff.keys() | continuations.keys(), key=lambda item: (len(item), item)):
        suffix = history[1:]
        while suffix not in rows:
            suffix = suffix[1:]
        adjustment, inherited = rows[suffix]
        adjustment += backoff.get(history, 0.0)
        residuals = inherited.copy()
        for token, probability in continuations.get(history, {}).items():
            residuals[token] = probability - unigrams[token] - adjustment
        rows[history] = adjustment, residuals

        key = 1
        for token in history:
            key = key * vocab_size + token
        keys.append(key)
        context_bias.append(scale * adjustment)
        indices.extend(residuals)
        updates.extend(scale * residual for residual in residuals.values())
        offsets.append(len(indices))

    return {
        "keys": np.array(keys, dtype=np.int64),
        "offsets": np.array(offsets, dtype=np.int64),
        "indices": np.array([*indices, 0], dtype=np.int64),
        "updates": np.array([*updates, 0], dtype=np.float32),
        "context_bias": np.array(context_bias, dtype=np.float32),
        "base": base,
        "known": known,
    }
