# PyCribe4Meeting

## 1. Objective

오픈소스 및 공개 사전학습 모델을 사용하여 Windows PC에서 로컬로 동작하는 실시간 다화자 회의 음성인식 시스템을 개발한다.

가장 중요한 목표는 제한된 하드웨어 자원에서도 실시간으로 동작하는 것이다.

Windows Live Caption과 같은 사용 흐름으로 Windows에서 재생되는 시스템 오디오를 받아 한국어 음성을 실시간으로 전사하고, 화자별 발화를 A, B, C 등으로 구분하여 출력한다. 회의 앱, 브라우저, 동영상, 통화, 미디어 플레이어 등 앱 종류에 관계없이 시스템 재생 오디오 전체를 수집한다. 입력 오디오에서 발화를 감지하여 텍스트로 변환한다.

Windows 11에서는 WASAPI 루프백으로 재생 장치의 혼합 오디오를 수집한다. 기본 재생 장치 변경을 따라가고 여러 장치에서 동시에 재생되는 경우도 지원 대상으로 둔다. 마이크는 자신의 발화까지 전사하려는 사용자가 별도로 켤 수 있는 선택 입력이다. 여러 재생 장치나 마이크를 함께 사용할 때는 오디오 시간축을 맞추고 같은 발화가 중복 출력되지 않도록 한다. WASAPI 루프백이 제공하는 범위와 보호된 오디오 및 독점 모드의 제약은 [Microsoft WASAPI 문서](https://learn.microsoft.com/en-us/windows/win32/coreaudio/loopback-recording)를 참조한다.

출력 예시:

```text
A: 오늘 회의를 시작하겠습니다.
B: 개발 일정은 어떻게 되나요?
C: 다음 주까지 가능합니다.
A: 그러면 그렇게 진행하시죠.
```

화자가 빠르게 교대할 때 발화가 누락되지 않도록 경계를 확정하고, 화자별 누적 발언 시간을 집계한다.

## 2. Hardware Constraints

- OS: Windows 11
- GPU: NVIDIA RTX 3050 8GB
- Windows Native 실행 우선
- 단일 GPU
- 단일 회의 세션
- 시스템 재생 장치의 원래 채널 형식으로 수집하고, 모델별 샘플레이트와 채널 수에 맞춰 변환
- 선택 입력은 단일 채널 마이크
- 제한적인 CPU 및 GPU 연산 자원 고려

RTX 3090이나 고성능 서버 GPU를 전제로 설계하지 않는다.

가능한 한 sherpa-onnx 기반 모델과 경량 ONNX 모델을 활용한다.

Zipformer는 CPU에서 실행한다. Pyannote와 CAM++는 호환 드라이버가 있으면 기본적으로 GPU를 사용한다. 초기화 실패나 추론 오류가 발생하면 해당 모델을 CPU로 전환한다.

## 3. Functional Requirements

필수 기능:

- WASAPI 루프백을 통한 앱 구분 없는 실시간 시스템 오디오 입력
- 기본 재생 장치 변경 및 여러 재생 장치의 동시 출력 지원
- 선택적 실시간 마이크 입력
- 한국어 Streaming ASR
- Speaker Diarization
- Speaker ID Tracking
- 주화자 중심 발화 구간 확정 및 누락 최소화
- Speaker-attributed ASR
- 실시간 화자별 텍스트 및 누적 발언 시간 표시
- 중앙 전사 카드에 발화 시작·종료 시간과 발성 중 상태 표시
- 화자 수 자동 추정 또는 최대 인원 지정, 전사 중 화자 표시 이름 수정
- 입력 모드 선택 및 장치 목록 새로 고침
- 세션 종료 후 전사 교정 및 TXT 저장
- 모든 추론의 로컬 실행
- 네트워크 연결 없이 추론 가능

개발 범위에서 제외하는 기능:

- 겹친 발화의 독립 분리 및 전사
- 회의 내용 요약
- LLM
- 번역
- 화자 실명 식별
- 사전 화자 등록
- Action Item 추출
- 데이터베이스
- 사용자 인증
- 외부 AI API
- 음성 인식 신경망 재학습

내부적인 모델 간 정렬 및 처리에는 Timestamp 또는 Audio Sample Index를 사용할 수 있다.

## 4. Model Selection Principles

모델 선정 시 다음 우선순위를 적용한다.

1. sherpa-onnx 공식 지원 모델
2. 경량 ONNX 기반 공개 모델
3. 기타 경량 공개 모델
4. PyTorch 기반 모델

단순히 가장 높은 Benchmark 성능을 가진 모델을 선택하지 않는다.

실제 한국어 회의 환경에서의 인식 성능, 실시간 처리 가능 여부, GPU 메모리 사용량, Windows 호환성을 종합적으로 고려한다.

각 모델의 코드와 가중치 라이선스를 확인한다.

모델 다운로드는 Hugging Face 또는 GitHub의 HTTPS 주소에서 시작하고, 각 서비스의 공식 다운로드 호스트만 경유한다. 배포처와 실제 파일 주소를 보여준 뒤 사용자 승인을 받는다.

## 5. Automatic Speech Recognition

### Primary ASR

다음 모델을 기본 ASR로 사용한다.

```text
sherpa-onnx-streaming-zipformer-korean-2024-06-16
```

공식 모델:

https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16

권장 구성:

- INT8 Encoder
- FP32 Decoder
- INT8 Joiner
- CPU Inference
- True Streaming
- Greedy Search를 초기 설정으로 사용
- 필요시 Modified Beam Search 검토

공식 Python API 및 Streaming Recognizer 구현을 재사용한다.

### Shared ASR Model

화자마다 별도의 ASR 모델을 로딩하지 않는다.

ASR Recognizer는 하나만 생성하며, 각 화자는 독립적인 Streaming State를 가진다.

```text
Shared Zipformer Recognizer
  ├── Speaker A Stream
  ├── Speaker B Stream
  ├── Speaker C Stream
  └── Speaker N Stream
```

가능한 경우 sherpa-onnx의 Multi-stream Decoding API를 활용한다.

화자별 Audio Stream에 시간 순서대로 음성을 입력하고, 중복 입력과 Chunk Boundary에서의 발화 누락을 방지한다.

동일 화자의 서로 멀리 떨어진 발화를 무조건 이어 붙이지 않고 Endpoint 및 발화 경계를 고려하여 Stream State를 관리한다.

회의 용어나 예문을 직접 입력하거나 일반 텍스트 또는 JSON에서 불러와 로컬 학습한다. 기본 스무딩은 KenLM `lmplz`의 Modified Kneser–Ney이며, 조정 빈도 구간이 비어 있거나 할인 계수가 유효하지 않으면 같은 차수의 Witten–Bell을 사용하고 알림을 표시한다. 학습과 모델 로딩이 완료되면 세션을 시작할 수 있다. 차수는 `2~6`에서 설정하며 기본값은 `3`이다. 공식 SentencePiece 토크나이저가 있으면 해당 서브워드 분절을 사용한다. 학습한 LM은 용어 보너스의 크기를 계산한다. 서브워드 FST는 선택적 선행 문맥, 낮은 단독 보너스와 실패 시 잠정 점수 회수를 사용한다. 스트리밍 빔 검색이 후보를 선택하기 전에 ONNX Joiner에서 보정하고, 일반 후보의 스텝당 로그확률 하락에 상한을 둔다. 텍스트 토큰의 확률 질량은 그대로 유지하며 `<unk>`와 blank의 확률은 보존한다. 가중치 기본값은 `0.15`이며 GUI에서 조절할 수 있다.

앱의 기본 시작 상태에는 예상 용어와 LM 보정이 없다. 적용한 LM은 전사 세션을 바꿔도 재사용하고, 앱 종료나 전체 모델 재로딩 시 예상 용어와 함께 초기화한다.

### Alternative ASR

Zipformer의 한국어 인식 성능이 충분하지 않을 경우 다음 모델을 비교한다.

- sherpa-onnx Korean Offline Zipformer
- sherpa-onnx SenseVoice Small
- sherpa-onnx Whisper
- faster-whisper

Qwen3-ASR은 사용하지 않는다.

ASR 모델은 Configuration을 통해 교체할 수 있도록 구현한다.

## 6. Speaker Diarization

가능한 한 sherpa-onnx 기반으로 구현한다.

우선 검토 대상:

- sherpa-onnx-pyannote-segmentation-3-0
- sherpa-onnx에서 지원하는 경량 Speaker Segmentation 모델
- sherpa-onnx Speaker Embedding Extractor
- ERes2Net
- ECAPA-TDNN
- Silero VAD

sherpa-onnx의 [Speaker Diarization API](https://k2-fsa.github.io/sherpa/onnx/c-api/html/speaker_diarization.html)는 오프라인 방식이다. 실시간 화자 분류에는 짧은 오디오 구간을 순차적으로 분석하고 구간 간 화자 ID를 연결하는 처리가 필요하다.

필요한 경우 다음 구조를 구현한다.

```text
Rolling Audio Window
        ↓
Speaker Segmentation
        ↓
Local Speaker Activity
        ↓
Speaker Embedding
        ↓
Online Speaker Tracking
        ↓
Global Speaker ID
```

전체 회의 데이터를 매번 다시 처리하거나 전체 음원을 반복적으로 Clustering하는 방식을 피한다.

Rolling Window 간 Local Speaker ID를 Global Speaker ID로 매핑한다.

회의 전체에서 Speaker ID가 일관되게 유지되어야 한다.

초기 설정 후보:

- Processing Window: 5~10초
- Window Hop: 0.5~1초
- Maximum Speakers: 8명
- Minimum Speaker Duration: 실험을 통해 결정
- Speaker Matching Threshold: 실험을 통해 결정

위 설정은 고정 요구사항이 아니며 모델의 실제 입력 조건과 측정 결과에 따라 변경한다.

Sherpa 기반 Diarization의 성능이나 개발 복잡도가 적절하지 않다면 NVIDIA Streaming Sortformer 또는 Nemotron Diarization을 대체 후보로 검토한다.

Pyannote와 CAM++의 백엔드는 실제 추론 속도와 GPU 장치 상태를 기준으로 개별 선택한다.

## 7. Backchannels and Speaker Boundaries

짧은 맞장구가 겹치면 앞서 확정된 주화자를 이어 붙인다. 이어서 다른 사람이 단독으로 발화하면 그 시점에 화자를 전환한다. 음성이 남아 있는 짧은 공백은 앞뒤 화자가 같을 때 복원한다. 화자 근거가 부족한 음성은 미확정 구간으로 남긴다.

## 8. Speaker Tracking and Speaking Time

Pyannote는 발화 위치와 지역 화자를 찾고 CAM++ 임베딩과 시간 창의 활동 일치도로 회의 전체에서 화자 ID를 유지한다. 확정한 각 구간의 샘플 수를 화자별로 더해 누적 시간을 계산한다. 무음을 제외하고 한 음성 구간은 한 번만 집계한다.

## 9. System Architecture

```text
WASAPI 시스템 소리 / 마이크 / 둘 다
  → 오디오 버퍼
  → Pyannote 발화 구간 감지
  → CAM++ 화자 추적 및 경계 확정
  → 공용 Zipformer 인식기와 화자별 상태
  → 실시간 자막과 발언 시간
  → 전사 교정 및 TXT 저장
```

## 10. Resource Optimization

본 프로젝트의 핵심 설계 제약이다.

다음 원칙을 적용한다.

- ASR 모델은 한 번만 로딩
- 화자별 Streaming State만 독립적으로 관리
- CPU 기반 INT8 추론 우선
- ONNX Runtime 활용
- Pyannote와 CAM++의 CPU/CUDA 처리 시간 비교
- 모델별 CUDA 메모리와 오류 상태 관리
- FP16 또는 INT8은 실제 성능과 호환성을 확인한 후 적용
- 모델별 CPU Thread 수 최적화
- Thread Oversubscription 방지
- Audio Ring Buffer의 최대 크기 제한
- Inference Queue의 최대 크기 제한
- 불필요한 Audio Copy 방지
- 장시간 실행 시 메모리 누수 방지
- GPU OOM 발생 시 명확한 오류 보고 및 복구

모델 크기가 작다는 이유만으로 실제 GPU 메모리 사용량이나 추론 속도가 충분하다고 가정하지 않는다.

GPU 메모리 사용량과 CPU 사용량을 직접 측정한다.

초기 성능 목표:

```text
GPU Hardware: RTX 3050 8GB
Peak Application VRAM: 5GB 이하 목표
Normal Speech Latency: 2~5초
End-to-End Processing RTF: 1.0 미만
Continuous Operation: 60분 이상
Dropped Audio Frames: 0
```

위 목표는 실제 측정 결과를 기반으로 조정하되 RTX 3050 8GB에서 정상 동작해야 한다는 조건은 유지한다.

일반 발화와 짧은 화자 전환이 반복되는 조건을 각각 측정한다.

## 11. User Interface

최소 기능만 구현한다.

- 시스템 소리, 마이크, 둘 다 선택 및 장치 목록 새로 고침
- 캡처 상태 표시
- 선택적 마이크 켜기 및 장치 선택
- Start
- Stop
- 실시간 화자별 텍스트 및 누적 시간 출력
- 일시 정지 및 재개, 종료 후 연속된 동일 화자 카드 병합 및 전사 교정
- TXT 저장
- 시작 시 모델별 SHA-256 확인, 승인한 모델 전체 교체 및 자동 로딩 상태 표시
- 모델 메뉴에서 수동 다운로드, 확인 및 재로딩
- CPU 및 GPU 사용량 확인

작업 공간을 왼쪽, 가운데, 오른쪽 세 열로 구성하고 각 열 안에서 패널을 위아래로 배치한다. 기본 배치는 왼쪽에 입력 설정과 회의 자료, 가운데에 실시간 전사와 화자별 발언 구간, 오른쪽에 세션 상태와 조작 버튼을 둔다. 전사 카드는 세션 시작부터의 경과 시간을 표시한다. 문서 첨부는 준비 중이며 예상 용어는 일반 텍스트 또는 JSON으로 입력한다.

```text
화자 A    00:00 - 00:04
오늘 회의를 시작하겠습니다.

화자 B    00:04 - 00:08
첫 번째 안건은 무엇인가요?

화자 C    발성 중
첫 번째 안건은
```

회의 내용 요약은 수행하지 않는다.

UI 개발에 앞서 CLI 환경에서 전체 Pipeline의 정상 동작을 먼저 검증한다.

## 12. Implementation Phases

### Phase 0: Environment Verification

- Windows 환경 조사
- WASAPI 루프백으로 시스템 오디오 캡처 검증
- CPU 및 GPU 확인
- NVIDIA Driver 및 CUDA 확인
- Python 가상환경 구성
- sherpa-onnx 설치
- 모델 다운로드
- ONNX Runtime 호환성 확인
- 각 모델의 라이선스 확인
- 개별 모델 Smoke Test

기존 시스템 전역 설정을 불필요하게 변경하지 않는다.

### Phase 1: Sherpa Streaming ASR

- WASAPI 루프백으로 시스템 재생 오디오 수집 및 모델 입력 형식 변환
- 기본 재생 장치 전환 및 여러 장치 동시 재생 처리
- 선택적 마이크 입력 및 입력 간 시간축 정렬
- Korean Zipformer Streaming ASR
- CPU INT8 추론
- Partial 및 Final Result 관리
- 여러 독립 Stream 처리
- CPU 사용량 및 RTF 측정

### Phase 2: Speaker Diarization

- Speaker Segmentation
- Speaker Embedding
- Online Speaker Tracking
- Overlap Detection
- Speaker-specific ASR Routing
- A, B, C 형태의 실시간 출력

### Phase 3: Speaker Boundaries and Time

- 맞장구와 짧은 화자 전환 처리
- 음성 구간 누락 및 중복 집계 검증
- 화자별 누적 발언 시간 정확도 평가

### Phase 4: Optimization

- CPU/GPU 부하 최적화
- GPU 메모리 최적화
- Thread 수 최적화
- Queue 및 Buffer 최적화
- 장시간 실행 안정성
- 실제 End-to-End Latency 측정

### Phase 5: UI and Packaging

- 간단한 로컬 UI
- TXT 저장
- Windows 설치 스크립트
- 실행 스크립트
- README 작성

## 13. Evaluation

실제 모델을 실행하고 다음 항목을 측정한다.

ASR:

- Korean CER
- WER
- 일반 발화 인식 정확도

Diarization:

- DER
- Speaker Confusion
- Speaker ID Switch
- 발화 누락률과 화자 전환 시점 오차
- 화자별 누적 발언 시간 오차

End-to-End:

- Speaker-attributed CER
- cpCER 또는 cpWER
- End-to-End Latency
- RTF
- Peak VRAM
- CPU Usage
- RAM Usage
- Audio Frame Drop
- 60분 연속 실행 안정성

화자별 구간과 전사가 표시된 한국어 회의 음원을 사용하여 정량 평가한다.

실제 회의실 환경의 음성에서도 추가로 평가한다.

다음 시나리오는 반드시 포함한다.

1. 단일 화자
2. 두 화자 교대 발화
3. 세 명 이상의 회의
4. 짧은 Backchanneling
5. 두 화자의 발화 끝과 시작이 짧게 겹치는 경우
6. 빠른 화자 교대
7. 맞장구 이후 주화자의 발화 유지
8. 장시간 발화하지 않은 화자의 재등장
9. 소음 및 Reverberation
10. 60분 이상 연속 실행
11. 마이크를 끈 상태에서 브라우저, 통화 앱, 미디어 플레이어의 재생 음성 전사
12. 여러 앱의 동시 재생, 기본 재생 장치 변경 및 여러 재생 장치의 동시 출력
13. 시스템 재생과 마이크를 함께 사용할 때의 화자 추적 및 중복 발화 처리

최종 ASR 정확도와 화자 전환 시 발화 손실을 함께 평가한다.

## 14. Software Structure

불필요한 추상화 및 복잡한 인프라 구축을 피한다.

```text
project/
  app/
    audio/
    asr/
    diarization/
    speaker_tracking/
    pipeline/
    transcript/
  frontend/
  models/
  configs/
  scripts/
  tests/
  benchmarks/
  outputs/
  docs/
  README.md
  AGENTS.md
  Work.md
  setup.ps1
  run.ps1
```

모델 경로, Device, Thread 수, Chunk Size, Threshold, Precision 등은 Configuration으로 관리한다.

개별 모델을 쉽게 교체할 수 있도록 구현한다.

## 15. Development Principles

- 설계 문서 작성에 그치지 않고 실제 실행 가능한 시스템을 구현한다.
- sherpa-onnx를 최대한 활용한다.
- 모델 학습을 수행하지 않는다.
- 공식 Repository 및 Model Card를 우선 참조한다.
- 존재하지 않는 모델이나 API를 가정하지 않는다.
- 각 단계에서 실제 모델을 실행하고 검증한다.
- 측정하지 않은 성능을 실제 측정 결과처럼 보고하지 않는다.
- RTX 3050 8GB보다 높은 사양을 전제로 문제를 해결하지 않는다.
- CUDA 가속의 효과를 측정하고 모델별 실행 장치를 기록한다.
- 필요시 더 경량인 모델이나 효율적인 Pipeline으로 변경한다.
- 불필요한 UI 개발과 Over-engineering을 피한다.
- 실제 사용자 개입이 필요한 경우에만 질문한다.
- 사용자 승인 없이 시스템 전역 설정을 변경하거나 파괴적인 명령을 실행하지 않는다.

## 16. Deliverables

- 전체 실행 가능한 소스코드
- 모델 다운로드 스크립트
- Windows 설치 스크립트
- 실행 스크립트
- 실시간 화자별 전사 UI
- 모델 Configuration
- 테스트 및 Benchmark 코드
- 실제 측정 결과
- 모델 선정 근거
- 모델 라이선스 및 제한사항
- README.md
- AGENTS.md
- Work.md

## 17. Start Working

현재 작업 디렉터리와 개발 환경을 먼저 조사하라.

AGENTS.md의 작업 지침과 이 문서의 요구사항을 기준으로 구현 계획을 수립한 후, Phase 0부터 검증한다.

구현 과정에서 발생하는 모델 호환성 문제 및 실행 오류를 직접 분석하고 수정하라.

각 Phase의 완료 여부는 실제 실행 결과와 테스트를 기반으로 판단하라.

프로젝트의 최종 목표는 RTX 3050 8GB가 장착된 일반 Windows PC에서 시스템 재생 오디오에서 한국어 다화자 음성을 로컬에서 실시간으로 전사하는 것이다.

sherpa-onnx와 경량 ONNX 모델을 활용해 제한된 하드웨어에서 화자 전환과 발화 시간을 안정적으로 처리한다.
