"""ONNX Runtime device selection for the diarization models."""
from importlib.metadata import PackageNotFoundError, distribution
import os
from statistics import median
import sys
from time import perf_counter

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
# Bound each session's CUDA arena and avoid reserving maximum cuDNN workspace.
CUDA_OPTIONS = {
    "device_id": "0",
    "gpu_mem_limit": str(1024**3),
    "arena_extend_strategy": "kSameAsRequested",
    "cudnn_conv_algo_search": "HEURISTIC",
    "cudnn_conv_use_max_workspace": "0",
}


def prepare_cuda(report):
    import onnxruntime as ort

    available = CUDA in ort.get_available_providers()
    if available:
        try:
            if sys.platform == "win32":
                add_cudnn_search_paths()
            ort.preload_dlls(directory="")
        except OSError as exc:
            report(f"CUDA 런타임을 불러올 수 없어 CPU로 실행 · {exc}")
            return False
    return available


def add_cudnn_search_paths() -> None:
    try:
        nvidia = distribution("nvidia-cudnn-cu12").locate_file("nvidia")
    except PackageNotFoundError:
        return
    # cuDNN loads its engine DLLs by filename when a convolution first runs.
    # Keep the wheel directories on this process's search path for lazy loads.
    directories = (nvidia / name / "bin" for name in ("cudnn", "cuda_nvrtc", "nvjitlink"))
    paths = os.environ.get("PATH", "").split(os.pathsep)
    added = [str(path) for path in directories if path.is_dir() and str(path) not in paths]
    if added:
        os.environ["PATH"] = os.pathsep.join([*added, *paths])


class OnnxModel:
    def __init__(self, path, name, threads, device, report):
        self.path = path
        self.name = name
        self.threads = threads
        self.request = device
        self.report = report
        self.device = "cpu"
        self.session = self.create(CPU)
        self.input_name = self.session.get_inputs()[0].name

    def create(self, provider):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        providers = [(CUDA, CUDA_OPTIONS), CPU] if provider == CUDA else [CPU]
        session = ort.InferenceSession(str(self.path), options, providers=providers)
        if session.get_providers()[0] != provider:
            raise RuntimeError(f"{provider} could not initialize.")
        session.disable_fallback()
        return session

    def select(self, sample, cuda_available):
        if self.request == "cpu":
            return
        if not cuda_available:
            self.report(f"{self.name}: CUDA 런타임을 사용할 수 없어 CPU로 실행")
            return
        try:
            gpu = self.create(CUDA)
            gpu_ms = self.measure(gpu, sample)
        except Exception as exc:
            reason = str(exc).split("\n", 1)[0][:240]
            self.report(f"{self.name}: CUDA 초기화 실패 · {reason}")
            return

        if self.request == "auto":
            cpu_ms = self.measure(self.session, sample)
            # Require a margin to avoid frequent device flips from timing noise.
            self.report(f"{self.name}: CPU {cpu_ms:.1f}ms · CUDA {gpu_ms:.1f}ms")
            if gpu_ms >= cpu_ms * 0.90:
                return
        self.session = gpu
        self.device = "cuda"

    def measure(self, session, sample):
        inputs = {self.input_name: sample}
        session.run(None, inputs)
        times = []
        for _ in range(3):
            start = perf_counter()
            session.run(None, inputs)
            times.append((perf_counter() - start) * 1000)
        return median(times)

    def run(self, value):
        inputs = {self.input_name: value}
        try:
            return self.session.run(None, inputs)
        except Exception as exc:
            if self.device != "cuda":
                raise
            reason = str(exc).split("\n", 1)[0][:180]
            self.report(f"{self.name}: CUDA 처리 실패 · CPU로 전환 ({reason})")
        self.session = self.create(CPU)
        self.device = "cpu"
        return self.session.run(None, inputs)
