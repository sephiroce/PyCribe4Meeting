# 회의록 속기

Windows 11에서 브라우저, 통화 앱, 영상 등 PC에서 재생되는 한국어 음성을 실시간으로 전사합니다. 자막 창에서 화자를 A, B, C로 표시하고 확정된 전사를 TXT로 저장합니다. 시스템 오디오를 기본 입력으로 사용하며, 내 목소리도 전사하려면 마이크를 추가할 수 있습니다. 모델과 패키지를 설치한 뒤에는 인터넷 연결 없이 실행할 수 있습니다.

## Windows 11 설치

1. **Windows 11 x64**에 [Microsoft Visual C++ Redistributable x64](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)가 필요합니다. RTX 3050을 사용할 경우 CUDA 12.8을 지원하는 최신 NVIDIA 드라이버도 준비합니다. [PyTorch 설치 조합](https://pytorch.org/get-started/previous-versions/)
2. [GitHub Actions의 Windows installer](https://github.com/sephiroce/verbatim_transcript/actions/workflows/windows-installer.yml) 실행에서 **Windows-x64-installer**를 다운로드하고 압축을 풉니다.
3. `VerbatimTranscript-Setup-x64.exe`를 실행합니다. Python이 포함되어 있으며 설치 중에 추론에 필요한 Python 패키지를 받습니다. NVIDIA 드라이버가 있으면 **NVIDIA GPU 가속**을 선택할 수 있습니다. 이 옵션을 끄면 CPU 패키지가 설치됩니다.
4. 설치 후 시작 메뉴에서 **회의록 속기**를 열고 **모델 출처**를 눌러 배포처와 다운로드 주소를 확인합니다. 승인하면 약 182MiB의 모델을 내려받고 SHA-256을 검증합니다.

설치 위치는 `%LOCALAPPDATA%\Programs\VerbatimTranscript`입니다. Windows 설정의 **설치된 앱**에서 제거할 수 있습니다. 이전 설치본에서 업데이트하면 기존 모델 파일을 유지합니다.

## 모델 다운로드 승인

**모델 출처** 창에 각 모델의 배포 페이지, 실제 파일 주소, 리디렉션을 허용하는 HTTPS 호스트가 표시됩니다. **모델 다운로드**를 누르고 확인 창에서 **확인**을 선택해야 전송을 시작합니다. 초기 설치와 앱 실행 시에는 모델을 자동으로 받지 않습니다.

명령줄을 쓸 때는 먼저 주소 목록을 확인합니다. 아래 명령은 설치 경로에서 실행하며, 소스 체크아웃에서는 `.\python\python.exe` 대신 `.\.venv\Scripts\python.exe`를 사용합니다.

```powershell
.\python\python.exe -X utf8 scripts\download.py
.\python\python.exe -X utf8 scripts\download.py --download
.\python\python.exe -X utf8 scripts\download.py --check
```

첫 번째 명령은 주소만 표시합니다. `--download`는 주소를 다시 표시한 뒤 대화형 터미널에 `OK`를 입력해야 진행합니다. `--check`는 로컬 파일의 SHA-256만 검사합니다. Linux에서는 `./scripts/download.sh`에 같은 옵션을 사용합니다.

## Windows에서 자막 띄우기

1. 자막 창에서 **시작**을 누르고 통화, 브라우저 또는 동영상에서 음성을 재생합니다. 창을 다른 앱 위에 띄울지는 **항상 위**로 설정합니다.
2. 자기 목소리까지 필요하면 세션을 중지하고 마이크를 선택한 뒤 다시 시작합니다. 마이크가 표시되지 않으면 **장치 새로 고침**을 누르고 Windows의 마이크 설정을 확인합니다.
3. **중지** 후 마지막 발화가 확정되면 **TXT 저장**을 누릅니다. 저장한 파일에는 화자와 전사 문장만 들어갑니다. 새 세션을 시작하거나 창을 닫을 때 아직 저장하지 않은 전사가 있으면 저장 여부를 묻습니다.

Windows의 활성 재생 장치를 주기적으로 확인해 각각 WASAPI 공유 모드 루프백으로 수집합니다. 기본 장치를 바꾸거나 앱을 서로 다른 장치로 보내도 같은 세션에서 처리하도록 구성했습니다. 보호된 재생이나 독점 모드 스트림의 캡처 범위는 Windows와 드라이버의 제약을 따릅니다. [Microsoft WASAPI 루프백 문서](https://learn.microsoft.com/en-us/windows/win32/coreaudio/loopback-recording)

## 소스에서 설치 및 실행

설치 파일 없이 소스에서 실행하려면 [Python 3.11 x64](https://www.python.org/downloads/windows/)를 Launcher와 Tcl/Tk를 포함하여 설치합니다. PowerShell에서 `py -3.11 --version`을 확인한 뒤 실행합니다.

```powershell
git clone https://github.com/sephiroce/verbatim_transcript.git
cd verbatim_transcript
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1
```

GPU 없이 설치하려면 `setup.ps1` 명령에 `-CpuOnly`를 붙입니다. 이 경우 음원 분리도 CPU에서 실행되며 지연이 늘어날 수 있습니다. 스크립트는 프로젝트 안에 `.venv/`를 생성합니다. 모델을 승인하여 내려받으면 `models/`에 저장됩니다.

## 명령줄 실행 및 점검

아래 명령은 프로젝트 루트에서 실행합니다. 설치 앱에서 CLI를 쓰려면 설치 경로에서 `.\.venv\Scripts\python.exe` 대신 `.\python\python.exe`를 사용합니다. 실시간 CLI는 Ctrl+C로 중지합니다.

```powershell
.\.venv\Scripts\python.exe -m app --check-install
.\.venv\Scripts\python.exe -m app --list-devices
.\.venv\Scripts\python.exe -m app --output .\meeting.txt
.\.venv\Scripts\python.exe -m app --mic '<마이크 ID>' --output .\meeting.txt
.\.venv\Scripts\python.exe -m app --wav .\sample.wav --output .\sample.txt --benchmark .\metrics.json
```

- CUDA 활성화 여부 확인은 `.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"`로 합니다. CUDA 휠이 설치되어 있어도 드라이버에서 CUDA 장치를 사용할 수 없으면 기본 설정은 CPU를 고릅니다.
- `--check-install`은 모델 없이 추론 런타임을 점검합니다. 기본 모델 파일의 무결성은 `scripts/download.py --check`에서 별도로 확인합니다.
- `configs/default.json`에서 모델 경로, CPU 스레드 수, 음원 분리 장치, 화자 유사도 기준, 처리 간격을 바꿀 수 있습니다. 별도 설정 파일은 `--config <경로>`로 선택합니다. 모델의 상대 경로는 프로젝트 루트를 기준으로 합니다.
- `--benchmark`는 처리한 오디오 길이, 음원 분리한 구간 길이, 처리 시간, RTF, 최대 관측 프로세스 RSS, PyTorch가 기록한 최대 GPU 예약 메모리, 캡처 유실 추정값을 JSON에 저장합니다. WAV RTF는 처리량을 비교하는 지표입니다. Windows에서의 실제 자막 지연과 60분 안정성은 실시간 재생으로 확인해야 합니다.

## 모델과 현재 범위

| 용도 | 기본 모델 | 출처 및 라이선스 |
| --- | --- | --- |
| 한국어 스트리밍 전사 | sherpa-onnx Korean Zipformer. CPU에서 INT8 인코더·조이너와 FP32 디코더를 공유하고 화자별 상태를 유지합니다. | [공식 모델 카드, Apache-2.0](https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16) |
| 발화 구간 및 말 겹침 감지 | sherpa-onnx 배포 pyannote segmentation 3.0 INT8. 짧은 간격으로 이동하는 창의 중앙 구간을 확정합니다. | [sherpa-onnx 배포](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models), [원본 가중치 MIT](https://huggingface.co/pyannote/segmentation-3.0) |
| 세션 화자 추적 | sherpa-onnx CAM++ 임베딩과 창 사이 발화 일치도를 사용합니다. | [sherpa-onnx 배포](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models), [3D-Speaker, Apache-2.0](https://github.com/modelscope/3D-Speaker) |
| 두 동시 발화의 음원 분리 | TorchAudio 8 kHz Conv-TasNet Libri2Mix. 겹친 구간에만 실행하며 CUDA를 우선합니다. | [공식 번들](https://docs.pytorch.org/audio/2.5.0/generated/torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX.html), [TorchAudio 코드 BSD-2-Clause](https://github.com/pytorch/audio/blob/main/LICENSE). 가중치의 별도 재배포 조건은 번들 문서에서 확인되지 않아 저장소에는 다운로드 절차를 둡니다. |

분리 모델은 영어 Libri2Mix로 학습되었습니다. 한국어 중첩 발화에서의 정확도는 검증이 필요합니다. 동시 발화는 두 명까지 처리하고, 한 세션에서 기본 8명의 화자를 추적합니다. 기존 화자와 분리 채널의 연결 근거가 부족하면 잠정 화자 번호를 표시합니다. 마이크로 새어 들어온 시스템 오디오는 상관도 기반으로 줄이며, 스피커와 마이크 배치에 따라 잔향이 남을 수 있습니다.

## Linux 유닛 테스트

오디오 장치와 모델 추론을 테스트 대역으로 대체하므로 Windows 장치, GPU, 모델 다운로드 없이 실행할 수 있습니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy pytest
.venv/bin/python -m pytest -q
```

자막 창 테스트까지 포함하려면 Tcl/Tk와 Xvfb가 설치된 환경에서 `xvfb-run -a .venv/bin/python -m pytest -q`를 실행합니다. 테스트에는 모의 오디오와 모의 추론을 사용합니다.

## Windows 설치 파일 빌드

Linux에서 NSIS, curl, sha256sum을 준비하고 `./packaging/build-windows.sh`를 실행하면 `dist/VerbatimTranscript-Setup-x64.exe`와 SHA-256 파일이 생성됩니다. 빌드 스크립트는 배포용 Python 3.11 런타임을 내려받아 해시를 대조합니다. GitHub Actions는 같은 스크립트로 설치 파일을 만들고 Windows 러너에서 CPU 설치와 시작 메뉴 바로 가기를 점검합니다. [Python Build Standalone](https://github.com/astral-sh/python-build-standalone)

Windows 실기에서는 마이크를 끈 상태로 브라우저와 통화 앱 재생부터 확인하고, 이어서 기본·동시 재생 장치, 말 겹침, 60분 연속 전사를 점검합니다. 정량 평가 항목과 RTX 3050 8GB 목표는 [Work.md](Work.md)에 있습니다.
