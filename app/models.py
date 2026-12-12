"""Adapters for the local speech models."""
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

RATE = 16_000
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    models: dict[str, Path]
    threads: int = 2
    separator_device: str = "auto"
    speaker_threshold: float = 0.65
    max_speakers: int = 8
    hop_seconds: float = 0.75
    lookahead_seconds: float = 0.75
    separation_context_seconds: float = 0.28
    endpoint_seconds: float = 0.65

    @classmethod
    def load(cls, path: Path) -> "Settings":
        data = json.loads(path.read_text(encoding="utf-8"))
        data["models"] = {key: ROOT / value for key, value in data["models"].items()}
        settings = cls(**data)
        if not 1 <= settings.max_speakers <= 26 or settings.threads < 1:
            raise ValueError("max_speakers는 1~26, threads는 1 이상이어야 합니다.")
        if (
            settings.hop_seconds <= 0
            or settings.lookahead_seconds <= 0
            or not 0 < settings.separation_context_seconds <= settings.lookahead_seconds
            or settings.endpoint_seconds <= 0
            or not 0 < settings.speaker_threshold <= 1
        ):
            raise ValueError("처리 구간, 발화 종료 시간 또는 화자 매칭 기준이 올바르지 않습니다.")
        return settings

    def check_files(self) -> None:
        for key in ("tokens", "encoder", "decoder", "joiner", "segmentation", "embedding", "separation"):
            path = self.models.get(key)
            if path is None:
                raise ValueError(f"모델 설정이 비어 있습니다: {key}")
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"모델을 찾을 수 없습니다: {path}. 자막 창의 ‘모델 출처’를 확인하세요.")


class PyannoteSegmentation:
    """Expose the frame-level output of the Sherpa-distributed ONNX model."""

    def __init__(self, path: Path, threads: int):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        metadata = self.session.get_modelmeta().custom_metadata_map
        if int(metadata["sample_rate"]) != RATE:
            raise ValueError("The segmentation model must use 16 kHz audio.")
        self.window = int(metadata["window_size"])
        self.frame_shift = int(metadata["receptive_field_shift"])
        self.frame_center = (int(metadata["receptive_field_size"]) - 1) // 2
        self.input_name = self.session.get_inputs()[0].name
        speakers = int(metadata["num_speakers"])
        if int(metadata["powerset_max_classes"]) != 2:
            raise ValueError("Expected a single/pair-speaker powerset segmentation model.")
        groups = [(), *combinations(range(speakers), 1), *combinations(range(speakers), 2)]
        self.mapping = np.array(
            [[i in group for i in range(speakers)] for group in groups], dtype=bool
        )

    def activity(self, audio: np.ndarray) -> np.ndarray:
        scores, *_ = self.session.run(None, {self.input_name: audio[None, None, :]})
        if scores.ndim != 3 or scores.shape[-1] != len(self.mapping):
            raise ValueError(f"Unexpected segmentation output: {scores.shape}")
        labels = self.mapping[scores[0].argmax(axis=1)]
        # The outer half-frames have no predictions centered on them.
        frames = (np.arange(self.window) - self.frame_center + self.frame_shift // 2) // self.frame_shift
        return labels[np.clip(frames, 0, len(labels) - 1)]


class SherpaEmbedding:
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


class ConvTasNet:
    def __init__(self, path: Path, device: str, threads: int):
        import torch
        from torchaudio.models import conv_tasnet_base

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        torch.set_num_threads(threads)
        self.model = conv_tasnet_base(num_sources=2)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.eval().to(self.device)
        self.used_bytes = 0

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        mixture = resample_poly(audio, 1, 2).astype(np.float32, copy=False)
        tensor = self.torch.from_numpy(mixture)[None, None]
        try:
            separated = self.infer(tensor)
        except self.torch.cuda.OutOfMemoryError:
            if self.device.type != "cuda":
                raise
            self.model.to("cpu")
            self.device = self.torch.device("cpu")
            self.torch.cuda.empty_cache()
            from warnings import warn
            warn("GPU 메모리가 부족해 음성 분리를 CPU로 전환합니다.", RuntimeWarning)
            separated = self.infer(tensor)
        return resample_poly(separated, 2, 1, axis=-1)[:, :len(audio)]

    def infer(self, tensor) -> np.ndarray:
        with self.torch.inference_mode():
            separated = self.model(tensor.to(self.device))[0].cpu().numpy()
        if self.device.type == "cuda":
            self.used_bytes = self.torch.cuda.max_memory_reserved(self.device)
        return separated


def load_recognizer(settings: Settings):
    import sherpa_onnx

    return sherpa_onnx.OnlineRecognizer.from_transducer(
        **{name: str(settings.models[name]) for name in ("tokens", "encoder", "decoder", "joiner")},
        num_threads=settings.threads,
        sample_rate=RATE,
        decoding_method="greedy_search",
        provider="cpu",
    )
