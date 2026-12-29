# 실물 시연 기반 휴머노이드 물체 조작 모방학습

> Real-robot imitation learning on the ALICE M1 humanoid: ACT trained on 35 VR-teleoperated episodes (22 box-packing, 13 dented-can removal), object-centric masked observation (YOLOE + SAM 2.1), 30 Hz deployment on Jetson Orin, and an HG-DAgger intervention pipeline.

![실기에서 캔 6개를 상자에 넣는 장면](docs/media/real_6cans.gif)

**실기 자율 실행, 5배속.** 왼쪽은 헤드 카메라 원본, 오른쪽은 정책이 실제로 받는 입력입니다. 첫 캔을 잡은 뒤 약 85초 동안 6개를 모두 상자에 넣었습니다. 끝에 보이는 손은 다음 시험용 찌그러진 캔을 놓는 손입니다. ([MP4](docs/media/real_6cans.mp4))

| | |
| --- | --- |
| **과제** | 테이블 위 캔 6개를 6칸 상자에 하나씩 넣고, 찌그러진 캔은 따로 치우기 |
| **로봇** | ALICE M1 휴머노이드 (Jetson AGX Orin, 헤드 ZED 카메라, 자체 제작 그리퍼) |
| **정책** | ACT: RGB 640×360 + 관절 9개 → 50스텝 행동 묶음, 30 Hz |
| **데이터** | Quest VR 텔레옵 실물 시연 35개 (상자에 넣기 22개, 찌그러진 캔 치우기 13개) |
| **기간·팀** | 2026년 2학기 한양대 크래시랩, 6인 팀 |
| **담당** | 매니퓰레이션 파트 공동 개발 (데이터, 학습, 실기 배포, 시뮬레이션, HG-DAgger) |

## 핵심 내용

1. **녹화된 행동과 로봇이 받는 명령이 다르다는 문제를 데이터에서 고쳤습니다.** 그리퍼만 저역통과 필터를 지난 값이 녹화되고 있었고, 역필터로 원래 명령을 복원했습니다.
2. **정책이 볼 것만 남겼습니다.** 배경을 지우고 목표 캔과 집게만 입력해 6개 연속 성공을 확인했습니다. 목표 캔은 마스크로 고를 수 있습니다.
3. **느린 인식과 빠른 제어를 분리했습니다.** 약 10 Hz인 마스크 추적을 별도 스레드로 돌리고 정책은 30 Hz로 유지했습니다.
4. **사람이 개입한 구간만 다시 배우는 HG-DAgger 파이프라인을 구현했습니다.** 시뮬레이션에서 VR 개입부터 학습 데이터 변환까지 확인했습니다.

## 전체 구조

```mermaid
flowchart TB
    A[VR 텔레옵 시연] --> B[데이터 정제<br/>그리퍼 역필터]
    B --> C[ACT 학습]
    C --> D[ONNX 변환<br/>TensorRT 엔진]
    D --> E[Orin 실기 노드<br/>30 Hz]
    F[헤드 카메라] --> G[YOLOE 검출<br/>SAM 2.1 추적]
    G -->|목표 캔 + 집게| E
    E --> H{사람 개입?}
    H -->|AUTO| I[정책 명령]
    H -->|HUMAN| J[VR 명령<br/>정책은 추론만]
    J -->|개입 구간만| K[교정 데이터<br/>가중치 2.5]
    K --> C
```

## 1. 학습 데이터와 실행 명령의 불일치

**문제.** 실기에서 그리퍼가 늦게 닫혔습니다. 데이터 경로를 추적해 보니 팔은 필터 **전** 명령이, 그리퍼는 로봇 제어기의 필터 **후** 값이 행동으로 녹화되고 있었습니다. 정책이 이미 늦어진 값을 배우고, 실행할 때 같은 필터를 한 번 더 거친 것입니다.

**해결.** 제어기 필터를 1차 저역통과(τ = 0.265 s)로 보고 역으로 풀어 원래 명령을 복원했습니다.

```
x[k] = q[k-1] + (q[k] − q[k-1]) / α,   α = 1 − exp(−Δt/τ)
```

![필터에 의한 지연과 역필터 복원 결과](docs/media/gripper_inverse_filter.png)

**결과.** 따로 기록한 실제 명령과 비교한 평균 오차가 0.018 rad에서 **0.0015 rad**로 줄었습니다. 같은 값이 두 번 녹화된 프레임은 역필터에서 튀는 값을 만들기 때문에 먼저 보정했습니다.

코드: [`gripper/make_invgrip_dataset.py`](gripper/make_invgrip_dataset.py)

<details>
<summary>그리퍼 값이 모두 0으로 저장된 초기 데이터 복구 (17 에피소드)</summary>

- **원인:** 그리퍼 범위는 −0.7 ~ −0.08 rad인데 녹화 프로그램이 0–1로 잘라 저장해 전부 0이 됨
- **해결:**
  - **ROS 로그가 있는 5개:** 녹화와 동시에 받아 둔 실제 그리퍼 값을 시간에 맞춰 넣음
  - **로그가 없는 12개:** 위 5개를 정답으로 학습한 모델로 여닫은 시점을 추정
    1. 헤드 카메라에서 초록 집게의 간격·각도 등 특징 20개를 뽑아 여닫힘을 분류
    2. 집게가 가려지는 구간을 보완하려고 팔 궤적으로도 따로 분류
    3. 두 확률을 합치고 Viterbi로 짧은 오판을 걸러 여닫은 시점을 확정
    4. 그 시점에 맞춰, 실제 로그에서 잰 여닫는 속도와 모양으로 그리퍼 값을 채움
- **결과:** 정답이 있는 5개로 검증해 파지 횟수 모두 일치, 프레임 정확도 97.3–99%

코드: [`gripper/recovery/`](gripper/recovery)

</details>

## 2. 객체 중심 입력

**문제.** 원본 RGB 정책은 캔이 여러 개 놓이면 자주 막혔습니다. 확인한 실기 실행에서 사람 도움 없이 연속으로 넣은 것은 2개까지였습니다.

**해결.** 캔을 잡기 전까지는 목표 캔과 오른쪽 집게만 남긴 영상을 정책에 줍니다. YOLOE가 캔을 찾고 규칙으로 하나를 고르면 SAM 2.1 tiny가 추적합니다. 잡은 뒤에는 상자를 봐야 하므로 원본 영상으로 돌아갑니다. 학습 데이터도 같은 방식으로 만들었습니다.

| 움직이는 캔 추적 | 찌그러진 캔 구분 |
| --- | --- |
| ![사람이 옮긴 캔을 따라가는 장면](docs/media/mask_tracking.gif) | ![찌그러진 캔을 빨갛게 표시해 치우는 장면](docs/media/dented_can.gif) |
| 팔을 뻗는 중에 사람이 캔을 옮겨도 새 위치로 접근 (1.5배속) | CNN 분류기가 찌그러진 캔을 빨갛게 칠하면 정책이 상자 밖으로 치움 (3배속) |

**실시간 처리.** SAM 추적은 처음에 프레임당 169 ms가 걸려 30 Hz 제어를 막았습니다.

- TensorRT 변환과 CUDA Graph로 평균 **169 → 99 ms** (p95 197 → 116 ms)
- 추적을 별도 스레드로 분리하고, 영상이 늦은 만큼 행동 묶음의 앞부분을 건너뜀
- 목표 캔이 바뀌면 이전 캔을 향한 예측이 섞이지 않도록 앙상블 버퍼를 비움

코드: [`hgdagger/sam_input.py`](hgdagger/sam_input.py), [`act/chunk_sched.py`](act/chunk_sched.py)

## 3. 실기 배포

ACT를 ONNX로 내보내 Orin에서 TensorRT FP32 엔진으로 실행했습니다. 추론은 p95 **약 8.5 ms**, PyTorch와의 출력 차이는 최대 0.04° 이하입니다.

명령을 내보내는 곳은 항상 하나입니다. 다음 경우에는 상태 머신이 스스로 멈춥니다.

- 정책 출력이 갑자기 튈 때, 팔꿈치 토크가 한계를 넘을 때
- 카메라나 관절 상태가 끊겼을 때
- 텔레옵이 사람의 조작 없이 꺼졌을 때

기본값은 명령을 보내지 않는 dry-run이며, 자세 이동 → 점검 → 실행 순서를 거쳐야 정책이 시작됩니다.

코드: [`hgdagger/ros_node.py`](hgdagger/ros_node.py), [`hgdagger/ros_adapter.py`](hgdagger/ros_adapter.py), [`hgdagger/orin/`](hgdagger/orin)

## 4. HG-DAgger

![시뮬레이션에서 사람이 개입하는 장면](docs/media/sim_intervention.gif)

**시뮬레이션, 6배속.** 정책이 캔 앞에서 머뭇거리면 사람이 VR로 넘겨받아 캔을 잡고, 다시 정책에 넘깁니다.

| 상태 | 로봇 명령 | 정책 |
| --- | --- | --- |
| `AUTO` | ACT | 추론과 명령 |
| `HUMAN` | VR 텔레옵 | 추론만 하고 기록 (shadow) |
| `STOP` | 없음 | 정지 |

사람이 조종한 구간만 잘라 정답으로 쓰고, 재학습 때 시연보다 2.5배 자주 뽑습니다. 정규화 통계는 첫 모델 값으로 고정해 미세조정 중에 입출력 기준이 바뀌지 않게 했습니다. 상태 머신과 루프는 시뮬레이션과 실기가 같은 코드를 씁니다.

코드: [`arbiter.py`](hgdagger/arbiter.py) → [`loop.py`](hgdagger/loop.py) → [`segment.py`](hgdagger/segment.py) → [`train_act_real.py`](act/train_act_real.py)

## 5. 시뮬레이션과 실물 정합

![실물과 시뮬레이션 비교](docs/media/real_vs_sim.jpg)

- **사전 검증:** 자동으로 모은 시뮬레이션 시연 1,030개로 ACT를 학습해 캔 3개 집기를 재현
- **실물 정합:** Isaac Sim에 같은 작업 공간을 만들어 그리퍼 응답 오차를 0.066 → **0.006 rad**로 줄이고, 녹화 명령을 재생해 캔 3개 중 2개가 실물과 같은 칸에 들어감
- **한계:** 캔을 밀면서 잡는 접촉은 재현되지 않아, 성능 평가가 아닌 파이프라인 검증에만 사용

코드: [`sim_m1/`](sim_m1)

## 결과

### 실기

| 입력 | 학습 데이터 | 확인한 결과 |
| --- | --- | --- |
| 원본 RGB | 상자 시연 22개 | 사람 도움 없이 연속 2개. 이후에는 사람이 캔을 다시 놓아 줌 |
| 마스크 | 상자 시연 22개 (동일) | 6개를 넣었으나 실행 중 사람 팔이 화면에 들어와 무개입으로 세지 않음 |
| **마스크** | 상자 시연 22개 (동일) + 찌그러진 캔 시연 13개 | **6개 연속 성공, 약 85초** |

가장 좋았던 실행을 로그와 영상으로 확인한 결과이며 **성공률이 아닙니다.** 상자 과제의 학습 데이터는 세 모델이 같습니다. 세 번째 모델에 더한 13개는 찌그러진 캔을 치우는 별도 과제의 시연이라, 상자 과제 결과에 준 영향은 크지 않을 것으로 봅니다.

### 검증 오차

| 모델 | 첫 행동 오차 |
| --- | --- |
| 원본 RGB, 상자 과제 | 1.343° |
| 마스크, 상자 과제 | 1.322° |

검증 오차로는 두 입력이 거의 구분되지 않았지만 실기 동작은 달랐습니다. 오프라인 오차만으로 모방학습 정책을 고르기 어렵다는 것을 직접 확인했습니다.

## 한계와 다음 단계

- **반복 평가가 없습니다.** 같은 캔 배치로 여러 번 시험해 성공률과 신뢰구간을 내는 것이 먼저입니다.
- **실기 HG-DAgger는 하지 못했습니다.** 로봇 대여가 끝나 시뮬레이션까지만 확인했고, 교정 데이터가 성능을 얼마나 올리는지는 측정하지 못했습니다.
- **ACT는 언어를 입력받지 않습니다.** 지금은 규칙이 목표 캔을 고릅니다. 이를 "찌그러진 캔을 치워 줘" 같은 지시로 바꾸는 VLA 정책이 다음 관심사입니다.
- 같은 데이터에 최근 손끝 궤적을 영상에 그려 넣는 [TraceVLA 방식의 시각 프롬프트](act/trace_overlay.py)를 만들어 보았습니다. 아직 학습에는 쓰지 않았습니다.

## 저장소 구성

```text
├── act/          ACT 데이터 캐시, 학습, 추론 서버
├── gripper/      그리퍼 역필터와 초기 데이터 복구
├── hgdagger/     상태 머신, 실기 노드, 마스크 입력, 개입 구간 분할
│   ├── orin/     ONNX·TensorRT 변환, 추론 시간 측정, 재생 점검
│   └── tests/    로봇 없이 도는 단위 테스트
├── sim_m1/       Isaac Sim 환경, 실물 정합, 정책·HG-DAgger 실행
└── docs/media/   영상과 그림
```

## 실행

로봇, GPU, ROS 없이 상태 머신과 데이터 처리를 확인할 수 있습니다.

```bash
pip install -r requirements.txt
python -m unittest discover -s hgdagger/tests -t .
```

테스트 155개 중 하나는 저장소에 없는 녹화 파일이 필요해 건너뜁니다.

<details>
<summary>데이터 처리와 학습 순서</summary>

[공식 ACT 구현](https://github.com/tonyzhaozh/act)과 LeRobot 형식 데이터셋이 필요합니다.

```bash
python gripper/make_invgrip_dataset.py <원본 데이터셋> <새 데이터셋>
python act/prepare_cache.py <데이터셋> <캐시>
python act/train_act_real.py --act <ACT 경로> --cache <캐시> --output <출력> --steps 130000

# 교정 라운드
python hgdagger/segment.py <교정 데이터셋> segments.json
python act/prepare_cache.py <교정 데이터셋> <교정 캐시> --segments segments.json
python act/train_act_real.py --act <ACT 경로> --cache <캐시> --correction-cache <교정 캐시> \
    --resume <체크포인트> --lr 3e-6 --output <출력>
```

</details>

**포함하지 않은 것:** 데이터셋, 학습된 가중치, 로봇 모델(URDF·USD), 마스크 추적 모듈 본체, 로봇 접속 설정. 그래서 실기와 시뮬레이션 코드는 이 저장소만으로 실행되지 않습니다.

## 참고

- Zhao et al., [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705) (ACT)
- Kelly et al., [HG-DAgger: Interactive Imitation Learning with Human Experts](https://arxiv.org/abs/1810.02890)
- Ravi et al., [SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714)
- Zheng et al., [TraceVLA](https://arxiv.org/abs/2412.10345)

팀 프로젝트의 매니퓰레이션 코드를 포트폴리오용으로 정리한 저장소입니다. 그리퍼 하드웨어와 자율주행은 다른 팀원이 담당했습니다.
