"""Review and explicitly approve the published model downloads."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

ROOT = Path(__file__).resolve().parents[1] / "models"
MODEL_SIZE_SUMMARY = "전체 모델 다운로드 약 168 MiB · 설치 후 약 163 MiB"
RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
ZIPFORMER_PAGE = "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16"
ZIPFORMER = f"{ZIPFORMER_PAGE}/resolve/84fd200583460a3adb7f68b8dd6a740359a775ff"
SEGMENTATION_PATH = "pyannote/model.int8.onnx"
BPE_PATH = "zipformer/bpe.model"
FILES = {
    **{
        "zipformer/" + name: f"{ZIPFORMER}/{name}"
        for name in (
            "encoder-epoch-99-avg-1.int8.onnx",
            "decoder-epoch-99-avg-1.onnx",
            "joiner-epoch-99-avg-1.int8.onnx",
            "tokens.txt",
        )
    },
    BPE_PATH: f"{ZIPFORMER}/bpe.model",
    "campplus.onnx": (
        f"{RELEASE}/speaker-recongition-models/"
        "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    ),
    SEGMENTATION_PATH: (
        f"{RELEASE}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
    ),
}


@dataclass(frozen=True)
class ModelDownload:
    title: str
    page: str
    files: tuple[str, ...]
    size_summary: str


@dataclass(frozen=True)
class TransferProgress:
    file: str
    number: int
    count: int
    received: int
    total: int | None


MODELS = {
    "zipformer": ModelDownload(
        "Korean Zipformer", ZIPFORMER_PAGE,
        tuple(file for file in FILES if file.startswith("zipformer/")),
        "다운로드 약 134.7 MiB · 설치 후 약 134.7 MiB",
    ),
    "pyannote": ModelDownload(
        "Pyannote Segmentation 3.0 INT8",
        "https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models",
        (SEGMENTATION_PATH,),
        "다운로드 약 6.6 MiB · 설치 후 약 1.5 MiB",
    ),
    "campp": ModelDownload(
        "CAM++", "https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models#assets",
        ("campplus.onnx",),
        "다운로드 약 27 MiB · 설치 후 약 27 MiB",
    ),
}
REDIRECT_HOSTS = {
    "github.com": {"release-assets.githubusercontent.com", "objects.githubusercontent.com"},
    "huggingface.co": {"cas-bridge.xethub.hf.co", "cdn-lfs.huggingface.co", "cdn-lfs-us-1.hf.co",
                       "cdn-lfs-eu-1.hf.co", "us.aws.cdn.hf.co", "us.gcp.cdn.hf.co"},
}
CHECKSUMS = {
    "zipformer/encoder-epoch-99-avg-1.int8.onnx": "8d0b1aa24fbedd4e3948564ab7facd151b8ce9b0c48fc987c541de2de3af5697",
    "zipformer/decoder-epoch-99-avg-1.onnx": "b29cfb4575141e50a30a22b2c4579934f3d4f45b83c9c8c08c3aef5a3fa7abfc",
    "zipformer/joiner-epoch-99-avg-1.int8.onnx": "128b80a66a1f718488af8560f9d15895109b99ff3e573f0a0130e03774ef1ced",
    "zipformer/tokens.txt": "016bdf0965029263b7ad01b742366ee542ef0bef38261510e8176ff6f2e9e668",
    BPE_PATH: "1491bc92c47dfda4225f5b8930fba3cfa34c3b1ccd25e7d96c630a262f3e918d",
    "campplus.onnx": "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25",
    "pyannote/model.int8.onnx": "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
}


def allowed_host(url: str, hosts) -> str:
    target = urlsplit(url)
    host = target.hostname
    if (target.scheme != "https" or host is None or host not in hosts
            or target.port not in (None, 443) or target.username is not None):
        raise ValueError(f"허용되지 않은 모델 다운로드 주소: {target.scheme}://{host or ''}")
    return host


class PublisherRedirects(HTTPRedirectHandler):
    def __init__(self, origin: str):
        self.hosts = {origin, *REDIRECT_HOSTS[origin]}

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        allowed_host(newurl, self.hosts)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def source_text(model: str | None = None) -> str:
    selected = MODELS.values() if model is None else (MODELS[model],)
    sections = [
        "\n".join([spec.title, spec.page, *(FILES[file] for file in spec.files)])
        for spec in selected
    ]
    origins = {urlsplit(FILES[file]).hostname for spec in selected for file in spec.files}
    routes = ["\n".join([f"{origin}의 공식 다운로드 호스트", *sorted(redirects)])
              for origin, redirects in REDIRECT_HOSTS.items() if origin in origins]
    return "\n\n".join([*sections, *routes])


def matches(file: Path, expected: str | None) -> bool:
    if not file.is_file() or not file.stat().st_size:
        return False
    if expected is None:
        return True
    digest = sha256()
    with file.open("rb") as content:
        for block in iter(lambda: content.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def download(url: str, target: Path, expected: str | None, report, progress=None) -> None:
    if matches(target, expected):
        return
    origin = allowed_host(url, REDIRECT_HOSTS)
    opener = build_opener(PublisherRedirects(origin))
    target.parent.mkdir(parents=True, exist_ok=True)
    report(f"다운로드 중 · {target.name}")
    with TemporaryDirectory(dir=target.parent) as temporary:
        partial = Path(temporary) / target.name
        with opener.open(url, timeout=60) as response, partial.open("wb") as output:
            if progress is None:
                shutil.copyfileobj(response, output)
            else:
                length = response.headers.get("Content-Length", "")
                total = int(length) if length.isdecimal() else None
                received = 0
                progress(received, total)
                for data in iter(lambda: response.read(512 * 1024), b""):
                    output.write(data)
                    received += len(data)
                    progress(received, total)
        if expected is not None:
            report(f"SHA-256 확인 중 · {target.name}")
        if not matches(partial, expected):
            raise ValueError(f"모델 SHA-256 불일치: {target.name}")
        partial.replace(target)


def check_models(root: Path = ROOT, *, model: str | None = None) -> list[str]:
    files = FILES if model is None else MODELS[model].files
    return [file for file in files if not matches(root / file, CHECKSUMS[file])]


def install_approved_models(report=print, *, root: Path = ROOT, model: str | None = None,
                            progress=None, overwrite: bool = False) -> None:
    files = FILES if model is None else MODELS[model].files
    if not overwrite:
        _install_files(files, root, report, progress)
        return

    root.mkdir(parents=True, exist_ok=True)
    # Leave the installed model in place until every replacement has been verified.
    with TemporaryDirectory(dir=root) as temporary:
        staging = Path(temporary)
        _install_files(files, staging, report, progress)
        for file in files:
            target = root / file
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / file).replace(target)


def _install_files(files, root: Path, report, progress) -> None:
    for number, file in enumerate(files, 1):
        name = FILES[file].rsplit("/", 1)[-1]

        def transfer(received, total, *, file_name=name, position=number):
            progress(TransferProgress(file_name, position, len(files), received, total))

        update = transfer if progress is not None else None
        if file == SEGMENTATION_PATH:
            install_segmentation(root, report, update)
        else:
            download(FILES[file], root / file, CHECKSUMS[file], report, update)


def install_segmentation(root: Path, report, progress=None) -> None:
    segmentation = root / SEGMENTATION_PATH
    expected = CHECKSUMS[SEGMENTATION_PATH]
    if matches(segmentation, expected):
        return
    segmentation.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=segmentation.parent) as temporary:
        archive = Path(temporary) / "segmentation.tar.bz2"
        download(FILES[SEGMENTATION_PATH], archive, None, report, progress)
        report(f"압축 해제 및 SHA-256 확인 중 · {segmentation.name}")
        partial = Path(temporary) / segmentation.name
        with tarfile.open(archive) as bundle:
            entry = "sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"
            member = next((item for item in bundle if item.name.removeprefix("./") == entry), None)
            if member is None or not member.isfile() or member.size != 1_540_506:
                raise ValueError(f"배포 압축 파일에 올바른 {segmentation.name} 파일이 없습니다.")
            with bundle.extractfile(member) as model, partial.open("wb") as output:
                shutil.copyfileobj(model, output)
        if not matches(partial, expected):
            raise ValueError(f"모델 SHA-256 불일치: {segmentation.name}")
        partial.replace(segmentation)


def main() -> int:
    parser = argparse.ArgumentParser(description="PyCribe4Meeting 모델 출처 확인")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="출처를 표시하고 OK 승인 후 다운로드")
    mode.add_argument("--check", action="store_true", help="저장된 모델의 SHA-256만 확인")
    parser.add_argument("--model", choices=MODELS, help="지정한 모델만 처리")
    args = parser.parse_args()
    spec = MODELS[args.model] if args.model else None
    if args.check:
        invalid = check_models(model=args.model)
        if invalid:
            print("모델 누락 또는 SHA-256 불일치\n" + "\n".join(invalid), file=sys.stderr)
            return 1
        label = spec.title if spec else f"모델 파일 {len(FILES)}개"
        print(f"{label} SHA-256 확인 완료 · {ROOT}")
        return 0

    size_summary = spec.size_summary if spec else MODEL_SIZE_SUMMARY
    print(size_summary, source_text(args.model), sep="\n\n", flush=True)
    if not args.download:
        return 0
    if not sys.stdin.isatty():
        print("대화형 터미널에서만 다운로드를 승인할 수 있습니다.", file=sys.stderr)
        return 1
    try:
        if input("\n위 출처에서 모델을 받으려면 OK를 입력하세요: ").strip() != "OK":
            print("모델 다운로드를 취소했습니다.")
            return 0
        install_approved_models(model=args.model)
    except (EOFError, KeyboardInterrupt):
        print("\n모델 다운로드를 취소했습니다.")
        return 1
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        print(f"모델 다운로드 오류: {exc}", file=sys.stderr)
        return 1
    print(f"모델 준비 완료 · {ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
