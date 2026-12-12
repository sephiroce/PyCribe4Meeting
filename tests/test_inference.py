import numpy as np

from app.inference import CPU, CUDA, OnnxModel


class Session:
    def __init__(self, provider):
        self.provider = provider
        self.fail = False

    def get_inputs(self):
        from types import SimpleNamespace

        return [SimpleNamespace(name="audio")]

    def run(self, outputs, inputs):
        if self.fail:
            raise RuntimeError("CUDA out of memory")
        return self.provider


def model(monkeypatch, gpu_ms, requested="auto"):
    messages = []
    monkeypatch.setattr(OnnxModel, "create", lambda self, provider: Session(provider))
    monkeypatch.setattr(OnnxModel, "measure",
                        lambda self, session, sample: gpu_ms if session.provider == CUDA else 10)
    engine = OnnxModel("model.onnx", "Pyannote", 2, requested, messages.append)
    engine.select(np.zeros(10), cuda_available=True)
    return engine, messages


def test_gpu_is_selected_when_it_is_faster(monkeypatch):
    engine, _ = model(monkeypatch, gpu_ms=3)
    assert engine.device == "cuda"


def test_cpu_is_selected_for_insignificant_speedup(monkeypatch):
    engine, messages = model(monkeypatch, gpu_ms=9.8)
    assert engine.device == "cpu"
    assert any("CUDA 9.8ms" in message for message in messages)


def test_runtime_cuda_memory_error_switches_only_that_model_to_cpu(monkeypatch):
    engine, messages = model(monkeypatch, gpu_ms=20, requested="cuda")
    assert engine.device == "cuda"
    engine.session.fail = True
    assert engine.run(np.zeros(10)) == CPU
    assert engine.device == "cpu"
    assert any("CPU로 전환" in message for message in messages)
