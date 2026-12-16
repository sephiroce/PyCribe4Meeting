# PyCribe4Meeting

<img src="img/pycribe4meeting-logo.png" alt="PyCribe4Meeting 로고" width="480">

Windows 11에서 PC의 시스템 소리나 Windows 기본 마이크의 한국어 음성을 실시간 전사합니다. 화자별 자막과 누적 발언 시간을 표시하고, 세션을 종료한 뒤 본문을 편집하여 TXT로 저장할 수 있습니다. 모델과 실행 환경을 설치하면 전사는 오프라인에서 동작합니다.

![Windows에서 실시간 회의 전사를 실행한 화면](img/screenshot.png)

## Windows 11 설치

1. **Windows 11 x64**와 [Microsoft Visual C++ Redistributable x64](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)가 필요합니다. RTX 3050을 사용할 경우 CUDA 12 계열을 지원하는 NVIDIA 드라이버를 준비합니다. [ONNX Runtime CUDA 요구사항](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
2. [GitHub Releases](https://github.com/sephiroce/PyCribe4Meeting/releases/latest)에서 `PyCribe4Meeting-Setup-x64.exe`를 받습니다. 같은 곳의 `.sha256` 파일로 설치 파일의 SHA-256을 확인할 수 있습니다.
3. `PyCribe4Meeting-Setup-x64.exe`를 실행합니다. 설치 마법사는 CUDA 12를 지원하는 NVIDIA 드라이버를 감지하면 **NVIDIA GPU 가속**을 기본 선택합니다. 현재 드라이버와 선택한 환경의 예상 용량을 확인할 수 있습니다. Python이 포함되어 있으며 설치 중에 실행 환경에 필요한 패키지를 받습니다. [NVIDIA CUDA 12 호환 드라이버](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/)
4. 시작 메뉴에서 **PyCribe4Meeting**을 열면 앱이 모델의 SHA-256을 검사합니다. **필요한 모델 다운로드**가 뜨면 항목마다 모델 하나를 체크하고 배포 주소를 확인한 뒤 **선택 모델 일괄 다운로드**를 승인합니다.
5. 모델이 모두 준비되면 **모델 로딩 중** 창이 뜹니다. 로딩이 완료되면 창이 닫히고 **시작**이 활성화됩니다.

설치 위치는 `%LOCALAPPDATA%\Programs\VerbatimTranscript`입니다. Windows 설정의 **설치된 앱**에서 버전을 확인하거나 제거할 수 있습니다. 이전 설치본에서 업데이트하면 기존 모델 파일을 유지합니다.

설치 EXE는 이 위치의 `python/`에 앱 전용 Python과 패키지를 설치합니다. Windows용 KenLM `lmplz.exe`도 `tools/kenlm/`에 포함합니다. 설치와 시작 메뉴 실행은 격리 모드로 동작하며, 기존 Python 설치, 사용자 패키지, pip 설정, 시스템 PATH와 분리됩니다.

### 예상 용량

설치 마법사 첫 화면과 실행 환경 선택 화면에서 앱 용량을 볼 수 있습니다.

| 항목 | 다운로드 | 설치 후 디스크 사용량 |
| --- | --- | --- |
| Windows 설치 EXE | 약 50 MiB | — |
| 앱 및 실행 환경 · CPU 옵션 | 추가 약 100 MiB | 약 480 MiB |
| 앱 및 실행 환경 · NVIDIA GPU 옵션 | 추가 약 1.9 GiB | 약 3.2 GiB |
| 기본 경량 모델 3개 | 약 168 MiB | 약 163 MiB |

CPU와 GPU 중 선택한 앱 용량에 모델 용량을 더하면 됩니다. 패키지 버전에 따라 실제 크기가 달라질 수 있으며, 설치 중에는 임시 공간이 추가로 필요합니다.

## 모델 다운로드 승인

**필요한 모델 다운로드** 창은 사용 중인 구성을 기준으로 파일 누락이나 SHA-256 불일치를 표시합니다. 전사·발화 구간 감지·화자 추적 항목마다 체크박스로 모델 하나씩을 선택합니다. 첫 실행은 기본 경량 모델 세 개가 선택됩니다.

| 용도 | 기본 모델 | 대체 모델 |
| --- | --- | --- |
| 한국어 실시간 전사 | Korean Streaming Zipformer INT8 · 약 134.7 MiB | Korean Streaming Zipformer FP32 · 약 300 MiB |
| 발화 구간 감지 | Pyannote Segmentation 3.0 INT8 · 약 1.5 MiB | Pyannote Segmentation 3.0 FP32 · 약 5.7 MiB |
| 화자 추적 | CAM++ · 약 27 MiB | ERes2NetV2 · 약 68.1 MiB |

표의 용량은 설치 후 기준입니다. 모델을 선택하면 실제 다운로드 주소와 전송 용량도 표시됩니다. **선택 모델 일괄 다운로드**를 승인하면 선택한 모델 중 준비가 필요한 항목을 받아 SHA-256을 확인하고 선택 구성을 로딩합니다. 기본 모델과 대체 모델은 별도 파일에 저장되어 함께 보관할 수 있습니다. 두 Zipformer 모두 공식 SentencePiece 토크나이저를 포함합니다.

상단 **모델 → 모델 다운로드 및 확인**에서 모델 조합과 화자 분석 장치(**CPU** 또는 **GPU 우선**)를 바꿀 수 있습니다. 이미 받은 조합은 **선택 구성 사용**으로 즉시 적용합니다. 모델과 장치 선택은 다음 실행에도 유지됩니다. Zipformer는 CPU에서 실행합니다. GPU 우선은 Pyannote와 CAM++ 또는 ERes2NetV2에 적용되며, CUDA를 사용할 수 없는 모델은 CPU로 전환됩니다. 구성 변경이나 **모델 다시 로딩**은 예상 용어와 LM을 초기화합니다. **선택 모델 확인**은 로컬 SHA-256만 검사합니다.

명령줄을 쓸 때는 먼저 주소 목록을 확인합니다. 아래 명령은 설치 경로에서 실행하며, 소스 체크아웃에서는 `.\python\python.exe` 대신 `.\.venv\Scripts\python.exe`를 사용합니다.

```powershell
.\python\python.exe -I -X utf8 scripts\download.py --model zipformer
.\python\python.exe -I -X utf8 scripts\download.py --model zipformer --download
.\python\python.exe -I -X utf8 scripts\download.py --model zipformer --check
```

첫 번째 명령은 주소만 표시합니다. `--download`는 주소를 다시 표시한 뒤 대화형 터미널에 `OK`를 입력해야 진행합니다. `--check`는 로컬 파일의 SHA-256만 검사합니다. `--model`은 기본 모델 `zipformer`, `pyannote`, `campp`와 대체 모델 `zipformer-fp32`, `pyannote-fp32`, `eres2netv2`를 지원합니다. 생략하면 기본 모델 세 개를 대상으로 합니다.

Zipformer와 Pyannote FP32는 Hugging Face에서 받고, Pyannote INT8과 CAM++, ERes2NetV2는 Sherpa의 GitHub Releases에서 받습니다. 다운로드는 `huggingface.co`와 `github.com`의 HTTPS 주소에서 시작합니다. Hugging Face의 `us.aws.cdn.hf.co` 같은 공식 전송 호스트는 해당 서비스의 리디렉션에서만 허용합니다. 앱은 출처 화면에 표시된 호스트와 모델의 SHA-256을 확인합니다. [Hugging Face 다운로드 문서](https://huggingface.co/docs/hub/en/models-downloading)

## Windows에서 자막 띄우기

1. **입력 및 모델**에서 **시스템 소리**, **마이크**, 또는 **시스템 소리 + 마이크**를 선택합니다. **장치 새로 고침**으로 재생 장치와 Windows 기본 마이크 상태를 확인합니다. **화자 수**는 **자동** 또는 최대 인원을 선택합니다.
2. 자동 로딩이 끝나면 **시작**을 누릅니다. 로딩한 모델은 앱을 열어 둔 동안 다음 세션에도 재사용됩니다. 새 세션을 시작하기 전에 이전 전사가 지워진다는 안내와 TXT 저장 여부를 묻는 창이 표시됩니다.
3. **일시 정지** 중의 소리는 전사와 녹음에서 제외됩니다. **재개**하면 같은 세션에서 이어서 처리합니다. **화자 이름**에서 표시 이름을 바꾸면 카드, 구간, TXT에 반영됩니다.
4. **종료**하면 대기 오디오까지 처리하고 연속된 같은 화자의 전사 카드를 합칩니다. **전사 편집**에서 교정한 뒤 **TXT 저장**을 선택하면 본문과 화자별 발언 시간 합계가 저장됩니다.

작업 공간은 왼쪽, 가운데, 오른쪽 세 열로 구성됩니다. 기본 배치에서 왼쪽은 **입력 및 모델**과 **회의 자료**, 가운데는 **실시간 전사**와 **화자별 발언 구간**, 오른쪽은 **세션**을 표시합니다. 패널 제목을 끌어 열을 옮기거나 같은 열에서 위아래 순서를 바꿉니다. 가로·세로 구분선을 끌어 크기를 조절하고 **⋯** 메뉴로 패널을 분리하거나 다시 붙일 수 있습니다. **작업 공간 → 기본 배치 복원**으로 처음 배치로 돌아갑니다. 파형은 화자마다 다른 색을 사용하고 발언 목록을 스크롤해도 위에 고정됩니다.

전사 대기 오디오는 먼저 메모리에 최대 약 4초 분량을 보관합니다. 처리가 더 밀리면 임시 파일로 넘겨 캡처 순서대로 읽습니다. **종료**하면 대기분까지 전사합니다.

Windows의 활성 재생 장치를 주기적으로 확인해 각각 WASAPI 공유 모드 루프백으로 수집합니다. 기본 장치를 바꾸거나 앱을 서로 다른 장치로 보내도 같은 세션에서 처리하도록 구성했습니다. 보호된 재생이나 독점 모드 스트림의 캡처 범위는 Windows와 드라이버의 제약을 따릅니다. [Microsoft WASAPI 루프백 문서](https://learn.microsoft.com/en-us/windows/win32/coreaudio/loopback-recording)

## 세션 녹음

**시작**을 누르면 선택한 입력의 소리를 `문서\PyCribe4Meeting\녹음`에 날짜와 시간이 들어간 WAV 파일로 저장합니다. **파일 → 녹음 폴더 열기**에서 확인할 수 있습니다. 두 입력을 선택하면 시스템 소리와 마이크가 같은 파일에 저장됩니다. 전사 대기 여부와 관계없이 캡처 쪽에서 순서대로 기록하므로 무음과 인식이 빠진 구간도 재생할 수 있습니다.

녹음은 16 kHz, 16비트 PCM, 모노이며 1시간에 약 110 MiB를 사용합니다. 명령줄 실시간 전사에서 녹음하려면 `--record <새 WAV 경로>`를 지정합니다.

## 회의 용어로 전사 보정하기

**회의 자료 → 예상 용어 입력**에서 회의에 나올 이름이나 용어를 한 줄에 하나씩 쓰거나 **TXT·JSON 파일 불러오기**로 엽니다. 파일 인코딩은 UTF-8입니다. JSON에서 `terms`에는 보정할 용어를, `sentences`에는 용어 앞에 자주 나오는 문맥을 담은 예문을 넣습니다.

```json
{
  "terms": ["분기 실적", "데이터 플랫폼 팀"],
  "sentences": ["이번 안건은 분기 실적", "다음 발표는 데이터 플랫폼 팀"]
}
```

**N-gram 차수**는 `2`부터 `6`까지이며 기본값은 `3`입니다. **LM 가중치**는 `0`부터 `1`까지이며 기본값은 `0.15`입니다. 파일을 불러오거나 직접 입력한 뒤 **적용 → LM 적용 → 시작** 순서로 실행합니다. LM 학습과 모델 로딩이 끝날 때까지 **시작**은 비활성화됩니다. `0` 또는 빈 입력은 기본 인식을 사용합니다. 명령줄에서는 `--lm-text`, `--lm-order`, `--lm-weight`를 사용합니다. 기본값은 `configs/default.json`의 `lm_order`와 `lm_weight`에서 조정합니다.

시작 메뉴에서 앱을 열면 예상 용어가 비어 있으며 기본 인식으로 시작합니다. 적용한 보정은 이후 세션에도 재사용됩니다. 앱을 종료하거나 **모델 → 모델 다시 로딩**을 실행하면 입력한 용어와 보정 LM이 초기화됩니다. 파일에서 불러온 경우 원본은 읽기만 합니다.

앱은 회의 텍스트를 Zipformer 서브워드로 분절하고 지정한 차수의 언어 모델을 로컬에서 학습합니다. 기본 스무딩은 **KenLM `lmplz`의 Modified Kneser–Ney**입니다. 어느 차수에서든 조정 빈도 구간이 비어 있거나 할인 계수를 사용할 수 없으면 전체 LM을 같은 차수의 **Witten–Bell** 방식으로 학습하고 **언어 모델 학습 알림**을 표시합니다. Zipformer의 공식 `bpe.model`이 있으면 SentencePiece로 분절하며, **모델 출처 → Korean Zipformer**에서 승인하면 토크나이저를 추가할 수 있습니다. [KenLM 학습 문서](https://kheafield.com/code/kenlm/estimation/)

보정 경로는 용어를 서브워드 FST로 만들어 Sherpa 수정 빔 검색의 후보 선택 전에 적용합니다. 학습한 LM은 용어 보너스의 크기를 계산하는 데 사용됩니다. 예문에서 용어 앞에 확인된 문맥은 최대 `N-1`개 토큰까지 활용합니다. 앞 문맥 없이 등장하는 용어에는 더 작은 보너스를 주고, 일부만 일치한 경로의 잠정 보너스는 이어지는 토큰이 어긋날 때 FST에서 상쇄합니다. 보정 시 빔은 최대 8개 후보를 유지합니다. [Zhao et al., Interspeech 2019](https://www.isca-archive.org/interspeech_2019/zhao19d_interspeech.html)

음성 인식 로그 점수는 전사 토큰 사이에서만 재정규화하므로 blank와 `<unk>` 확률은 유지됩니다. 일반 후보가 정규화로 잃을 수 있는 로그확률은 디코딩 스텝당 `0.18 × LM 가중치` 이내로 제한합니다. 기본값에서 상한은 `0.027`입니다. Zipformer 어휘로 분절할 수 없는 용어는 보정 대상에서 제외합니다.

## 소스에서 설치 및 실행

설치 파일 없이 소스에서 실행하려면 [Python 3.11 x64](https://www.python.org/downloads/windows/)를 Launcher와 Tcl/Tk를 포함하여 설치합니다. PowerShell에서 `py -3.11 --version`을 확인한 뒤 실행합니다.

```powershell
git clone --recurse-submodules https://github.com/sephiroce/PyCribe4Meeting.git
cd PyCribe4Meeting
```

KenLM이 필요하면 아래 Windows 빌드 명령을 실행합니다. 앱은 이 빌드 결과나 PATH에 있는 기존 Windows용 lmplz.exe를 사용합니다.

PowerShell에서 설치하고 실행합니다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1
```

GPU 없이 설치하려면 `setup.ps1`에 `-CpuOnly`를 붙입니다. 실행 환경은 프로젝트의 `.venv/`에 설치됩니다. 승인하여 받은 모델은 `models/`에 저장됩니다.

## 명령줄 실행 및 점검

아래 명령은 프로젝트 루트에서 실행합니다. 설치 앱에서 CLI를 쓰려면 설치 경로에서 `.\.venv\Scripts\python.exe` 대신 `.\python\python.exe`를 사용합니다. 실시간 CLI는 Ctrl+C로 중지합니다.

```powershell
.\.venv\Scripts\python.exe -I scripts\launch.py --check-install
.\.venv\Scripts\python.exe -I scripts\launch.py --list-devices
.\.venv\Scripts\python.exe -I scripts\launch.py --output .\meeting.txt
.\.venv\Scripts\python.exe -I scripts\launch.py --record .\meeting.wav --output .\meeting.txt
.\.venv\Scripts\python.exe -I scripts\launch.py --mic '<마이크 ID>' --mic-only --output .\meeting.txt
.\.venv\Scripts\python.exe -I scripts\launch.py --wav .\sample.wav --output .\sample.txt --benchmark .\metrics.json
.\.venv\Scripts\python.exe -I scripts\launch.py --wav .\sample.wav --lm-text .\meeting-context.json --lm-order 5 --lm-weight 0.15 --output .\sample.txt
```

- 하단 발언 구간 패널과 명령줄의 모델 로드 메시지에서 Pyannote, 화자 임베딩 모델과 Zipformer의 실제 실행 장치를 확인할 수 있습니다.
- 하단 패널에 xRT를 표시하고, GUI 녹음이 끝나면 같은 이름의 `.metrics.json`에 저장합니다. JSON의 `rtf`는 실제 처리 시간 ÷ 처리한 오디오 길이입니다. 예를 들어 0.25면 오디오 1초를 처리하는 데 약 0.25초가 걸린 것입니다. 모델 로딩과 입력 대기 시간은 제외됩니다.
- `--check-install`은 모델 없이 추론 런타임을 점검합니다. 기본 모델 파일의 무결성은 `scripts/download.py --check`에서 별도로 확인합니다.
- `configs/default.json`의 `segmentation_device`와 `embedding_device`는 각각 `auto`, `cuda`, `cpu`를 지원합니다. `--config <경로>`로 설정 파일을 선택할 수 있으며 모델 상대 경로는 프로젝트 루트 기준입니다.
- `--benchmark`는 처리 시간과 RTF, CPU 및 메모리 사용량, 캡처 유실 추정값, 모델별 실행 장치, 화자별 발언 시간을 JSON으로 저장합니다. Windows 드라이버가 앱별 VRAM을 제공하면 최대 관측치도 기록합니다.

## 모델과 현재 범위

| 용도 | 기본 모델 | 출처 및 라이선스 |
| --- | --- | --- |
| 한국어 스트리밍 전사 | sherpa-onnx Korean Zipformer. CPU에서 INT8 인코더·조이너와 FP32 디코더를 공유하고 화자별 상태를 유지합니다. | [공식 모델 카드, Apache-2.0](https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16) |
| 발화 구간 및 말 겹침 감지 | sherpa-onnx 배포 pyannote segmentation 3.0 INT8. 짧은 간격으로 이동하는 창의 중앙 구간을 확정합니다. | [sherpa-onnx 배포](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models), [원본 가중치 MIT](https://huggingface.co/pyannote/segmentation-3.0) |
| 세션 화자 추적 | CAM++ 또는 ERes2NetV2가 목소리 특징을 비교해 화자 ID를 유지합니다. 새 화자를 추가할 때는 유효한 임베딩을 확인하고, 첫 화자 이후에는 연속된 단독 발화가 0.6초 이상인 구간을 사용합니다. | [sherpa-onnx 배포](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models), [3D-Speaker, Apache-2.0](https://github.com/modelscope/3D-Speaker) |

Zipformer는 CPU에서 실행합니다. Pyannote와 화자 임베딩 모델은 기본으로 CUDA를 우선 사용하고, 초기화나 추론이 실패한 모델은 CPU로 전환합니다. 기본 설정 파일의 장치를 `auto`로 변경하면 CPU와 CUDA 추론 속도를 비교해 장치를 선택합니다. Windows GPU 설치의 CUDA 및 cuDNN 패키지는 설치 중 내려받습니다. [ONNX Runtime CUDA 제공자](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## Windows 유닛 테스트

Windows PowerShell에서 소스 설치를 마친 뒤 실행합니다. 오디오 장치와 모델 추론에는 테스트 대역을 사용합니다. Windows 설치 파일을 빌드하면 실제 KenLM 학습 테스트도 함께 실행할 수 있습니다.

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
```

## Windows 설치 파일 빌드

Windows 11 x64에서 아래 항목을 한 번 준비합니다. 빌드 스크립트는 준비된 파일과 도구를 확인한 뒤 컴파일과 패키징을 실행합니다.

1. **Git for Windows x64** 설치 프로그램을 실행합니다. 설치 후 새 PowerShell에서 `git --version`으로 확인합니다. [Git 공식 다운로드](https://git-scm.com/install/windows)
2. **MSYS2 x64**를 기본 경로 `C:\msys64`에 설치하고 시작 메뉴에서 **MSYS2 UCRT64**를 엽니다. `pacman -Syu`를 실행합니다. 창을 닫으라는 안내가 나오면 같은 UCRT64 창을 다시 열고 `pacman -Syu`를 다시 실행합니다. [MSYS2 공식 설치 안내](https://www.msys2.org/docs/installer/) · [업데이트 안내](https://www.msys2.org/docs/updating/)
3. **MSYS2 UCRT64** 창에서 Git, GCC, Boost, CMake, Ninja, NSIS 패키지를 설치합니다. [MSYS2 패키지 목록](https://packages.msys2.org/) · [NSIS UCRT64 패키지](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-nsis)

   ```bash
   pacman -S --needed git mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-boost \
       mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-nsis
   ```

4. Windows PowerShell에서 프로젝트와 고정된 KenLM 소스를 받습니다. 이미 복제한 폴더에서는 프로젝트 루트에서 `git submodule update --init -- third_party/kenlm`을 실행합니다. [KenLM 공식 저장소](https://github.com/kpu/kenlm)

   ```powershell
   git clone --recurse-submodules https://github.com/sephiroce/PyCribe4Meeting.git
   cd PyCribe4Meeting
   New-Item -ItemType Directory -Force .\.build\windows
   ```

5. **설치 EXE에 포함할 Windows Python 아카이브**를 받아 프로젝트의 `.build\windows\python-windows-x64.tar.gz`에 저장합니다. 내려받은 파일 이름만 바꾸고 압축은 그대로 둡니다. 빌드 시 SHA-256 `3e4a35e3c238e5090d36bf95c041d9052bc82d6e298cb912ba7f70f6c66cf81a`을 확인합니다. [Python 3.11.18 Windows x64 아카이브](https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.11.18%2B20261124-x86_64-pc-windows-msvc-install_only.tar.gz)

모든 준비를 마치면 프로젝트 루트의 **Windows PowerShell**에서 빌드합니다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\packaging\build-windows.ps1
```

MSYS2를 다른 위치에 설치했다면 명령 끝에 `-MsysRoot "D:\msys64"`를 붙입니다. 결과는 `dist\PyCribe4Meeting-Setup-x64.exe`와 같은 이름의 `.sha256` 파일입니다. GitHub Actions는 Windows 빌드 환경을 별도로 준비해 같은 스크립트로 컴파일하고 설치까지 검사합니다.

Windows 실기에서는 입력 전환, 짧은 맞장구, 화자 전환 정확도, 캡처 유실, RTX 3050 8GB의 60분 안정성을 각각 점검합니다. 정량 평가 항목은 [Work.md](Work.md)에 있습니다.

## 이후 작업

1. 회의 시작 전 참고 자료 첨부
   - 안건, 발표 자료, 용어집을 앱에 첨부하고, 자료에서 추출한 용어를 음성 인식에 반영합니다.
   - 첨부 자료와 입력한 텍스트를 향후 요약의 배경 정보로 활용합니다.
2. 겹쳐 말한 화자의 음성 분리와 각 발화의 독립 전사
3. 회의 목적과 용도에 맞는 회의록 작성 방법 및 출력 양식 정리
4. 저장된 음성을 대상으로 정확도를 우선한 오프라인 속기와 회의록 작성
