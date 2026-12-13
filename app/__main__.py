import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import signal
import sys
from threading import Event

from app import APP_NAME
from app.audio import list_devices
from app.kenlm import LM_ORDERS, find_lmplz
from app.models import ROOT, Settings
from app.session import Transcript, run_session


def check_install() -> None:
    import tkinter

    import onnx
    import onnxruntime
    import kaldi_native_fbank
    import psutil
    import sentencepiece
    import sherpa_onnx

    tkinter.Tcl().eval("package require Tcl")
    find_lmplz()
    if "CPUExecutionProvider" not in onnxruntime.get_available_providers():
        raise RuntimeError("ONNX Runtime CPU provider is unavailable.")
    if sys.platform == "win32":
        from app.audio import soundcard

        with soundcard():
            pass
    print(f"Python {sys.version.split()[0]} · ONNX Runtime {onnxruntime.__version__} · "
          + ", ".join(onnxruntime.get_available_providers()))


def main() -> int:
    parser = argparse.ArgumentParser(description=f"{APP_NAME} · 로컬 한국어 다화자 전사")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ui", action="store_true", help="자막 창 실행")
    mode.add_argument("--list-devices", action="store_true", help="시스템 오디오/마이크 장치 보기")
    mode.add_argument("--wav", type=Path, help="WAV 파일을 로컬에서 전사")
    mode.add_argument("--check-install", action="store_true", help="모델 없이 실행 환경과 추론 라이브러리 점검")
    parser.add_argument("--mic", metavar="ID", help="시스템 오디오와 함께 캡처할 마이크 ID")
    parser.add_argument("--mic-only", action="store_true", help="시스템 소리 없이 --mic 장치만 사용")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.json")
    parser.add_argument("--lm-text", type=Path, help="Zipformer 언어 모델에 사용할 UTF-8 TXT 또는 JSON")
    parser.add_argument("--lm-weight", type=float, help="Zipformer 언어 모델 로그 점수 가중치 (0~1)")
    parser.add_argument("--lm-order", type=int, choices=LM_ORDERS, metavar="N", help="KenLM N-gram 차수 (2~6)")
    parser.add_argument("--output", type=Path, help="확정 전사를 UTF-8 TXT로 저장")
    parser.add_argument("--record", type=Path, metavar="WAV", help="실시간 입력을 새 WAV 파일로 녹음")
    parser.add_argument("--benchmark", type=Path, help="실행 지표를 JSON으로 저장")
    args = parser.parse_args()
    if args.record and (args.wav or args.ui or args.check_install or args.list_devices):
        parser.error("--record는 명령줄 실시간 전사에서 사용하세요.")
    if args.record and any(path is not None and path.resolve() == args.record.resolve()
                           for path in (args.output, args.benchmark)):
        parser.error("녹음, 전사, 실행 지표는 각각 다른 파일 경로를 지정하세요.")

    try:
        if args.list_devices:
            for device in list_devices():
                kind = "시스템" if device.loopback else "마이크"
                print(f"{kind}\t{device.name}\t{device.id}")
            return 0

        settings = Settings.load(args.config)
        if args.lm_text:
            from app.language_model import read_corpus_file

            settings = replace(settings, adaptation_text=read_corpus_file(args.lm_text))
        if args.lm_weight is not None:
            if not 0 <= args.lm_weight <= 1:
                raise ValueError("--lm-weight는 0~1이어야 합니다.")
            settings = replace(settings, lm_weight=args.lm_weight)
        if args.lm_order is not None:
            settings = replace(settings, lm_order=args.lm_order)
        if args.check_install:
            check_install()
            return 0
        if args.ui:
            from app.ui import launch

            launch(settings)
            return 0
        if args.mic_only and (not args.mic or args.wav):
            raise ValueError("--mic-only는 실시간 모드에서 --mic ID와 함께 사용하세요.")
        if args.mic and not any(d.id == args.mic and not d.loopback for d in list_devices()):
            raise ValueError("--list-devices에서 확인한 마이크 ID를 입력하세요.")

        transcript = Transcript()
        stop = Event()

        def emit(event):
            transcript.update(event)
            if event.final and event.text:
                print(f"{event.speaker}: {event.text}", flush=True)

        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
        previous = signal.signal(signal.SIGINT, lambda *_: stop.set())
        try:
            result = run_session(
                settings, stop, emit, lambda msg: print(msg, file=sys.stderr), lambda _: None,
                wav=args.wav, microphone=args.mic,
                include_system=not args.mic_only, recording_path=args.record,
            )
        except Exception:
            if args.output and transcript.final:
                transcript.save(args.output)
            raise
        finally:
            signal.signal(signal.SIGINT, previous)
        if args.output:
            transcript.speaker_seconds = result.speaker_seconds
            transcript.save(args.output)
        if args.record:
            print(f"녹음 저장 · {args.record.resolve()}")
        if args.benchmark:
            measurements = asdict(result)
            measurements["rtf"] = result.rtf
            args.benchmark.write_text(json.dumps(measurements, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:
        if args.ui and sys.stderr is None and sys.platform == "win32":
            from ctypes import windll

            windll.user32.MessageBoxW(None, str(exc), APP_NAME, 0x10)
        else:
            print(f"오류: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
