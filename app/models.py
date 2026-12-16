"""Adapters for the local speech models."""
from dataclasses import dataclass, replace
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from app.inference import OnnxModel
from app.kenlm import LM_ORDERS

RATE = 16_000
ROOT = Path(__file__).resolve().parents[1]
ASR_MODEL_KEYS = ("tokens", "encoder", "decoder", "joiner")


@dataclass(frozen=True)
class Settings:
    models: dict[str, Path]
    threads: int = 2
    segmentation_device: str = "cuda"
    embedding_device: str = "cuda"
    speaker_threshold: float = 0.65
    max_speakers: int = 8
    hop_seconds: float = 0.75
    lookahead_seconds: float = 0.75
    endpoint_seconds: float = 0.65
    adaptation_text: str = ""
    lm_weight: float = 0.15
    lm_order: int = 3

    @classmethod
    def load(cls, path: Path) -> "Settings":
        data = json.loads(path.read_text(encoding="utf-8"))
        data["models"] = {key: ROOT / value for key, value in data["models"].items()}
        data.pop("separator_device", None)
        data.pop("separation_context_seconds", None)
        settings = cls(**data)
        devices = {"auto", "cpu", "cuda"}
        if not {settings.segmentation_device, settings.embedding_device} <= devices:
            raise ValueError("화자 분석 장치는 auto, cuda 또는 cpu여야 합니다.")
        if not 1 <= settings.max_speakers <= 26 or settings.threads < 1:
            raise ValueError("max_speakers는 1~26, threads는 1 이상이어야 합니다.")
        if not isinstance(settings.adaptation_text, str) or not 0 <= settings.lm_weight <= 1:
            raise ValueError("adaptation_text는 문자열이고 lm_weight는 0~1이어야 합니다.")
        if type(settings.lm_order) is not int or settings.lm_order not in LM_ORDERS:
            raise ValueError("lm_order는 2~6 사이의 정수여야 합니다.")
        if (
            settings.hop_seconds <= 0
            or settings.lookahead_seconds <= 0
            or settings.endpoint_seconds <= 0
            or not 0 < settings.speaker_threshold <= 1
        ):
            raise ValueError("처리 구간, 발화 종료 시간 또는 화자 매칭 기준이 올바르지 않습니다.")
        if path.resolve() == ROOT / "configs/default.json":
            settings = settings.with_saved_models()
        return settings

    def active_models(self) -> tuple[str, ...]:
        from scripts.download import MODELS, ROOT as MODEL_ROOT

        return tuple(key for key, spec in MODELS.items()
                     if all(self.models.get(slot) == MODEL_ROOT / file for slot, file in spec.paths.items()))

    def with_model(self, key: str) -> "Settings":
        from scripts.download import MODELS, ROOT as MODEL_ROOT

        paths = {slot: MODEL_ROOT / file for slot, file in MODELS[key].paths.items()}
        return replace(self, models={**self.models, **paths})

    def with_saved_models(self) -> "Settings":
        from scripts.download import MODELS, ROOT as MODEL_ROOT

        try:
            selected = json.loads((MODEL_ROOT / "selection.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self
        settings = self
        if isinstance(selected, dict):
            device = selected.get("device")
            if device in ("cpu", "cuda"):
                settings = replace(settings, segmentation_device=device, embedding_device=device)
            selected = selected.get("models")
        if isinstance(selected, list):
            for key in selected:
                if isinstance(key, str) and key in MODELS:
                    settings = settings.with_model(key)
        return settings

    def save_model_selection(self) -> None:
        from scripts.download import ROOT as MODEL_ROOT

        with TemporaryDirectory(dir=MODEL_ROOT) as temporary:
            staged = Path(temporary) / "selection.json"
            device = "cpu" if {self.segmentation_device, self.embedding_device} == {"cpu"} else "cuda"
            staged.write_text(json.dumps({"models": self.active_models(), "device": device}), encoding="utf-8")
            staged.replace(MODEL_ROOT / staged.name)

    def check_files(self, *, verify_checksum: bool = False,
                    keys: tuple[str, ...] = (*ASR_MODEL_KEYS, "segmentation", "embedding")) -> None:
        from scripts.download import ROOT as MODEL_ROOT, CHECKSUMS, matches

        for key in keys:
            path = self.models.get(key)
            if path is None:
                raise ValueError(f"모델 설정이 비어 있습니다: {key}")
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"모델을 찾을 수 없습니다: {path}. 자막 창의 ‘모델 출처’를 확인하세요.")
            if verify_checksum and path.is_relative_to(MODEL_ROOT):
                expected = CHECKSUMS.get(path.relative_to(MODEL_ROOT).as_posix())
                if expected and not matches(path, expected):
                    raise ValueError(f"모델 SHA-256 불일치: {path}. ‘모델 출처’에서 확인하세요.")


class PyannoteSegmentation(OnnxModel):
    """Expose the frame-level output of the Sherpa-distributed ONNX model."""

    def __init__(self, path: Path, threads: int, device: str, cuda_available: bool, report):
        super().__init__(path, "Pyannote", threads, device, report)
        metadata = self.session.get_modelmeta().custom_metadata_map
        if int(metadata["sample_rate"]) != RATE:
            raise ValueError("The segmentation model must use 16 kHz audio.")
        self.window = int(metadata["window_size"])
        self.frame_shift = int(metadata["receptive_field_shift"])
        self.frame_center = (int(metadata["receptive_field_size"]) - 1) // 2
        speakers = int(metadata["num_speakers"])
        if int(metadata["powerset_max_classes"]) != 2:
            raise ValueError("Expected a single/pair-speaker powerset segmentation model.")
        groups = [(), *combinations(range(speakers), 1), *combinations(range(speakers), 2)]
        self.mapping = np.array(
            [[i in group for i in range(speakers)] for group in groups], dtype=bool
        )
        frames = (np.arange(self.window) - self.frame_center + self.frame_shift // 2) // self.frame_shift
        self.frames = np.maximum(frames, 0)
        sample = np.random.default_rng(0).normal(0, 0.05, (1, 1, self.window)).astype(np.float32)
        self.select(sample, cuda_available)

    def activity(self, audio: np.ndarray) -> np.ndarray:
        scores, *_ = self.run(audio[None, None, :])
        if scores.ndim != 3 or scores.shape[-1] != len(self.mapping):
            raise ValueError(f"Unexpected segmentation output: {scores.shape}")
        labels = self.mapping[scores[0].argmax(axis=1)]
        # The outer half-frames have no predictions centered on them.
        return labels[np.minimum(self.frames, len(labels) - 1)]


class SherpaEmbedding:
    device = "cpu"

    def __init__(self, path: Path, threads: int):
        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(path), num_threads=threads, provider="cpu"
        )
        if not config.validate():
            raise ValueError(f"Invalid speaker embedding configuration: {path}")
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def __call__(self, audio: np.ndarray) -> np.ndarray | None:
        if len(audio) < RATE * 0.35 or np.max(np.abs(audio)) < 1e-4:
            return None
        stream = self.extractor.create_stream()
        stream.accept_waveform(RATE, np.ascontiguousarray(audio))
        stream.input_finished()
        if not self.extractor.is_ready(stream):
            return None
        embedding = np.asarray(self.extractor.compute(stream), dtype=np.float32)
        norm = np.linalg.norm(embedding)
        return embedding / norm if np.isfinite(norm) and norm > 0 else None


def embedding_name(path: Path | None) -> str:
    from scripts.download import ERES2NETV2_PATH

    return "ERes2NetV2" if path and path.name == ERES2NETV2_PATH else "CAM++"


class SpeakerOnnxEmbedding(OnnxModel):
    """Run 3D-Speaker embeddings with the same Kaldi features as Sherpa."""

    def __init__(self, path: Path, threads: int, device: str, cuda_available: bool, report):
        import kaldi_native_fbank as knf

        super().__init__(path, embedding_name(path), threads, device, report)
        metadata = self.session.get_modelmeta().custom_metadata_map
        if (metadata.get("framework") != "3d-speaker"
                or metadata.get("feature_normalize_type") != "global-mean"
                or int(metadata["sample_rate"]) != RATE):
            raise ValueError("Expected the packaged 16 kHz 3D-Speaker embedding model.")
        self.fbank_type = knf.OnlineFbank
        self.fbank_options = knf.FbankOptions()
        self.fbank_options.frame_opts.snip_edges = False
        self.fbank_options.frame_opts.dither = 0
        self.fbank_options.mel_opts.num_bins = 80
        self.fbank_options.mel_opts.high_freq = -400
        self.normalize_samples = metadata.get("normalize_samples") == "1"
        sample = np.random.default_rng(0).normal(0, 0.05, (1, 100, 80)).astype(np.float32)
        self.select(sample, cuda_available)

    def __call__(self, audio: np.ndarray) -> np.ndarray | None:
        if len(audio) < RATE * 0.35 or np.max(np.abs(audio)) < 1e-4:
            return None
        fbank = self.fbank_type(self.fbank_options)
        waveform = audio if self.normalize_samples else 32768 * audio
        fbank.accept_waveform(RATE, waveform)
        fbank.input_finished()
        features = np.asarray([fbank.get_frame(i) for i in range(fbank.num_frames_ready)],
                              dtype=np.float32)
        features -= features.mean(axis=0)
        vector = self.run(features[None, :, :])[0][0]
        norm = np.linalg.norm(vector)
        return vector / norm if np.isfinite(norm) and norm > 0 else None


def load_recognizer(settings: Settings, report=lambda _: None, *, notify=None):
    import sherpa_onnx

    paths = {name: str(settings.models[name]) for name in ASR_MODEL_KEYS}
    options = dict(
        num_threads=settings.threads,
        sample_rate=RATE,
        provider="cpu",
    )
    if not settings.adaptation_text.strip() or not settings.lm_weight:
        return sherpa_onnx.OnlineRecognizer.from_transducer(**paths, **options, decoding_method="greedy_search")

    from app.language_model import build_adapted_models
    from scripts.download import CHECKSUMS, ROOT as MODEL_ROOT, matches

    tokenizer = settings.models["tokens"].with_name("bpe.model")
    if tokenizer.is_relative_to(MODEL_ROOT):
        expected = CHECKSUMS.get(tokenizer.relative_to(MODEL_ROOT).as_posix())
        if expected and tokenizer.exists() and not matches(tokenizer, expected):
            raise ValueError(f"토크나이저 SHA-256 불일치: {tokenizer}. ‘모델 출처’에서 확인하세요.")

    with TemporaryDirectory(prefix="pycribe-lm-") as temporary:
        decoder, joiner = build_adapted_models(
            settings.models["decoder"], settings.models["joiner"], settings.models["tokens"],
            settings.adaptation_text, settings.lm_weight, Path(temporary),
            tokenizer_path=tokenizer if tokenizer.is_file() else None, order=settings.lm_order, report=report,
            notify=notify,
        )
        paths.update(decoder=str(decoder), joiner=str(joiner))
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            **paths, **options, decoding_method="modified_beam_search", max_active_paths=8,
        )
