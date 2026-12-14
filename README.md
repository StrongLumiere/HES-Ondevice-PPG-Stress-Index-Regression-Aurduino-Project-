# HES · 30초 PPG로 60초 √SI 추정

Arduino Mega 2560이 맥파를 64 Hz로 30초간 측정하고, 맥박 간격으로 계산한 √SI와 동일 기록의 60초 기준 추정값을 표시합니다. 웹 대시보드는 원시 파형과 박동 간격을 별도로 분석합니다.

> 연구·참고용입니다. 색상은 임상 판정 기준이 아닙니다. 건강 상태 평가와 진단은 의사와 상담하세요.

## 실행

1. **시연** — 저장소 루트에서 `python -m http.server 8000 --bind 127.0.0.1 --directory dashboard` 실행 후 [대시보드](http://127.0.0.1:8000)에서 **합성 데이터 시연**을 선택합니다.
2. **보드** — Arduino IDE에 Adafruit GFX, GC9A01A, BusIO를 설치하고 [스케치](firmware/HES_PPG_SI/HES_PPG_SI.ino)를 Mega 2560으로 빌드합니다. [StressSI.h](firmware/HES_PPG_SI/StressSI.h)는 같은 폴더에 둡니다.
3. **측정** — Chrome 또는 Edge에서 64 Hz 보드 회귀 모드를 선택합니다. 시리얼 모니터를 닫고 Web Serial로 USB 115200 또는 Bluetooth SPP 9600에 연결합니다. 측정 버튼을 누른 뒤 30초 동안 움직임을 줄입니다.

| 연결 | Mega 2560 핀 |
| --- | --- |
| PPG / Beat | A0 / A1 |
| GC9A01A CS / DC / RST | D10 / D9 / D8 |
| SPI MOSI / SCK | D51 / D52 |
| Serial1 TX / RX | D18 / D19 |

줄바꿈으로 명령을 끝냅니다. `S` 시작, `X` 중단, `P` 연결 확인. 정상 측정은 `START`, `FMT,B1`, 1,920개 샘플, `END`, `SI,OK,SI30,sqrtSI30,estimatedSqrtSI60,BPM,nPPI` 순서입니다. 품질 검사 실패 시 `SI,HOLD,사유`가 전송됩니다.

## 보드와 웹의 계산

보드는 0.5–5 Hz 필터와 50 ms 간격의 히스토그램을 사용합니다. 전체 338개 구간으로 적합한 선형식은 `추정 √SI60 = 0.58699253 × √SI30 + 1.47260884`입니다. LOW는 5 미만, MODERATE는 5 이상 6 미만, HIGH는 6 이상입니다.

웹은 A0와 A1을 교차 검증하고 필요하면 A0를 단독 분석합니다. 원본 CSV에 누락을 보존하며 웹 분석용 보간은 전체 5% 이하, 연속 0.1초 이하로 제한합니다. 보드의 정상 결과는 별도로 표시합니다. 웹의 RMSSD 기반 보조 점수와 √SI는 단위가 다릅니다.

## WESAD 실험

15명, 60초 후보 714개 중 350개가 품질 검사를 통과했습니다. 30초도 유효한 338개를 피험자별로 분리해 평가했습니다. 아래 수치는 교차검증 예측의 전체 오차입니다.

| 방법 | MAE ↓ | RMSE ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| 30초 직접 계산 | 0.9919 | 1.8739 | 0.1938 |
| **보드용 단일 특징 선형 회귀** | 0.7748 | 1.2504 | 0.6410 |
| 9개 특징 선형 회귀 | 0.7622 | 1.3940 | 0.5538 |
| Random Forest | 0.7759 | **1.2131** | **0.6621** |
| XGBoost | **0.7423** | 1.2271 | 0.6543 |

단일 특징 회귀는 직접 계산 대비 MAE를 약 21.9% 줄였습니다. 조건별 역빈도 가중치는 RF에서만 전체 MAE를 개선했습니다. Stress 구간은 6명·15개뿐입니다. 첫 30초가 60초 기준 구간에 포함되며, 새로운 센서에서의 정확도와 심리적 스트레스 예측 성능은 검증되지 않았습니다.

![측정 시간별 MAE와 품질 통과율](results/exp5_duration.png)

## 실험 재현

[WESAD 원자료](https://archive.ics.uci.edu/dataset/465/wesad)를 이용 조건에 따라 별도로 확보하고 `research/archive/WESAD/S2/S2.pkl` 형태로 배치합니다. 신뢰할 수 있는 원본 pickle만 사용하세요. Python 3.11 환경에서 아래 순서로 실행합니다.

```sh
cd research
python -m pip install -r requirements.txt
python wesad_xy.py
python exp1_direct.py
python exp2_regression.py
python exp3_weighted.py
python exp4_ablation.py
python exp5_duration.py
python exp5_plot.py
```

결과는 실행 폴더에 생성됩니다. [집계표](results/)는 직접 계산, 회귀, 가중 회귀, 특징 제거, 측정 시간 비교 순입니다. 시간 비교의 `common`은 전 길이 공통 114개, `matched20`은 20~50초 공통 305개, `available`은 시간별 유효 구간입니다. [EDA 노트북](research/EDA.ipynb)은 초기 탐색용이며 최종 비교는 위 스크립트를 기준으로 합니다.

데이터 출처 · Schmidt et al. (2018), [Introducing WESAD](https://doi.org/10.1145/3242969.3242985). 측정 시간 단축 참고 · [Lee et al. (2023)](https://doi.org/10.3390/s23125511).
