# Malicious URL Cascade

## 최종 실험 · 보고서 v3-3

악성 URL 탐지에서 1단계 모델이 정상으로 판단한 일부 URL의 GRU 계산을 생략하면 얼마나 빨라지고, 그 대가로 악성을 몇 건 더 놓치는지 평가했다. 최종 정제 데이터는 **718,666건**이다. URL 무작위 시험은 107,723건(악성 51,211건), 등록 도메인을 분리한 시험은 109,507건(악성 50,913건)이다. 각 시험에서 GRU 단독과 캐스케이드 6개를 비교했다. [최종 보고서 v3-3](https://app.notion.com/p/424aebb23ee0809a8cbac7a4fa43839c) · [14개 구성의 검산표](evidence/final-report-v3-3/primary-metrics.csv)

**주 측정**에서 캐스케이드 12개 모두 GRU 단독 대비 악성 재현율 손실 1%p 미만과 1,000건 배치 처리 시간 단축을 충족했다(보고서 5.2절, 95% 구간 기준). 같은 회차의 GRU 단독과 비교한 단축률 중앙값은 **1.4~5.0%**였다. 재검사율별로 시간을 따로 잰 5.4절에서는 **도메인 HGB 무작위 5%**의 시간 단축 판정이 유보됐다.

| HGB 경계 5% 재검사 | 재검사 예산 | 기본 분기 대비 되찾은 악성 | 같은 예산의 무작위 재검사 |
|---|---:|---:|---|
| URL 무작위 분할 · 본발표 예시 | 1,532건 | 60건 | 30개 시드 평균 22.0건, 시드 0은 19건 |
| 도메인 분할 · 시연 예시 | 990건 | 14건 | 30개 시드 평균 10.9건, 영상의 시드 0은 3건 |

무작위 분할에서는 GRU 단독의 악성 재현율이 가장 높았다. 시간을 줄여야 하는 경우 HGB 경계 5%는 캐스케이드 중 추가 미탐이 가장 적었다(377건). 도메인 분할에서는 HGB 기본의 오탐률이 일곱 구성 중 가장 낮았다(4.60%). [분모·비교 기준과 검산 방법](evidence/final-report-v3-3/README.md)

### 재현과 제출 현황

| 필요한 작업 | 자료와 실행 범위 |
|---|---|
| 최초 실행의 주 결과 검산 | 점수 ZIP과 측정 ZIP 두 개로 혼동행렬, 추가 미탐, 재검사, 짝측정 시간을 대조한다. [실행 방법과 검산 범위](evidence/final-report-v3-3/README.md) |
| 저장된 v1 결과를 바탕으로 추가 분석 | [v2 분석 안내](experiments/final_report_v2/README.md). 완전한 v1 실행 폴더가 필요하며, 기존 점수 재검산·검증 점수 재계산·새 시간 측정을 구분한다. |
| 데이터 준비부터 새 학습·평가 | [v1 전체 재실행](experiments/upstream_partition/README.md#최종-실험-v1-전체-재실행)의 `rerun_v1.py`. 새 실행 결과를 만들며 게시된 보고서와 수치가 같다는 보장은 없다. |
| 최초 실행의 모델·입력·측정 자료 찾기 | [보관 자료 안내](experiments/upstream_partition/README.md#실행-자료-보관-위치). 팀 Drive 보관 묶음에는 일부 실행 입력·기록이 빠져 있으므로 압축을 푸는 것만으로 전체 실행 폴더가 완성되지 않는다. |

11월 29일 기준 팀 Notion에는 국문·영문 최종 보고서와 발표 자료가 정리되어 있다. 12월 7일까지 남은 작업은 **보고서·발표 자료·코드를 합친 제출 ZIP 제작 및 열기 검사, 실제 발표 순서로 리허설과 강의실 영상 재생 확인, LMS 제출 및 접수 확인**이다. 기존 코드 ZIP은 코드만 담고 있다.

저장소에는 v1 실행 코드와 v2 분석·문서 생성 코드가 있다. v3 보고서 생성기는 저장소에 포함되어 있지 않다. 아래의 11월 24일·11월 16일 실험과 Experiment A/B는 당시 조건과 결과를 보존한 기록이다.

## 참고 · 2026-11-24 원저자 전처리 기준 재실험

학습·검증·시험에 배정한 뒤 각 집합 안에서 전처리 문자열이 같은 첫 행을 남긴다. 무작위 분할과 등록 도메인 분할 각각에서 같은 GRU의 단독 성능과 1단계 분기를 추가한 성능을 비교한다.

원래 표기의 무작위 시험에서 HGB 경계 5% 재검사는 1,000건 처리 중앙값을 42.31 ms에서 38.59 ms로 줄였고, 전체 시험 112,984건에서 악성을 451건 더 놓쳤다. 등록 도메인 분할에서 같은 구성은 7.64% 느렸고 악성을 46건 더 놓쳤다.

[한국어 보고서 PDF](docs/upstream-partition-20261124/report-ko.pdf) · [Word](docs/upstream-partition-20261124/report-ko.docx) · [성능·실측 시간과 행 목록](evidence/upstream-partition-20261124/README.md) · [실험 조건과 재실행 방법](experiments/upstream_partition/README.md)

당시 코드와 기록은 [11월 24일 병합본](https://github.com/andrew427dev/malicious-url-cascade/tree/5fc1b2d67f2a99292ba3b4fb4c4f59bfa577166a)에 보관되어 있다.

## 참고 · 2026-11-16 정제 데이터 재실험

11월 16일 보고서는 세 원자료의 라벨 충돌·중복을 정제한 **717,793행**을 사용한다. 학습 70% / 검증 15% / 시험 15%를 기준으로 하고, **같은 검증 15% 전체**를 모델 선택·sigmoid 보정·분기 기준 선택에 사용한다. 로지스틱 회귀와 트리 부스팅을 대안적인 1단계 모델로 비교하며 도메인 그룹 분할도 별도로 재학습한다.

[한국어 보고서 PDF](docs/clean-rerun/report-ko.pdf) · [편집 가능한 보고서](docs/clean-rerun/report-ko.md) · [실험 코드와 실행 안내](experiments/clean_rerun/README.md) · [교수님 피드백 이행 확인](docs/clean-rerun/feedback-check.md) · [집계 증거](evidence/clean-rerun-shared-validation)

이전 5/5/5 검증 실험의 시험 결과를 본 후 검증 설계를 변경했다. 동일 시험 집합의 추가 평가이며 처음 보는 맹검 시험으로 주장하지 않는다. 정제는 명시한 입력 중복·상충 라벨의 해결이고, 남은 모든 라벨을 외부 정답으로 검증했다는 뜻은 아니다.

**아래 Experiment A/B 설명과 수치는 데이터 문제 발견 전의 보존 기록이다.** 위 정제 재실험의 결과·분할·시간 측정과 구별한다.

Can a lightweight classifier skip recurrent inference on likely benign URLs while keeping the loss in malicious recall within one percentage point? This three-person Computer Security project at Hankuk University of Foreign Studies measures both the extra malicious URLs missed and the time saved per request.

Experiment A reproduces Munna Ram's character 3-gram GRU. Experiment B trains a separate GRU on domain-separated data and places a logistic regression gate in front of it. The project adds a domain-overlap audit, selective GRU execution and an end-to-end timing benchmark. [Upstream model](https://github.com/munna0912/URL_CLASSIFIER/tree/835bd5e1710531407c0b5ca09da3d7c3de8d1bbc) · [Technical report](docs/report.md) · [Reproduction guide](docs/reproduction.md)

## How the cascade classifies one URL

```mermaid
flowchart TD
    U["URL string"] --> F["Extract 18 numeric features"]
    F --> T1["Standardize features and score with logistic regression"]
    T1 --> G{"Malicious score below threshold?"}
    G -->|Yes| N["Return benign"]
    G -->|No| T2["Run character GRU and numeric branch"]
    U -. "Tokenize forwarded URLs" .-> T2
    F -. "Reuse unscaled features" .-> T2
    T2 --> R["Return malicious or benign"]
```

A T1 score equal to the threshold forwards the URL to T2. T2 outputs a benign score and classifies an exact score of 0.5 as benign. An additional false negative is a malicious URL caught by T2 alone and missed because the cascade exited early. All dataset URLs are processed as strings offline. [Inference code](urlcascade/core.py) · [Boundary tests](tests/test_core.py)

## Experiment A/B · archived results

| Question | Observation | Evidence |
| --- | --- | --- |
| How closely did A reproduce internal validation accuracy? | At epoch 20 the upstream notebook recorded **98.34%** and the team obtained **98.40%**. The team model detected **68,895 of 70,394** malicious URLs (**97.87% recall**). | [A results and confusion matrix](evidence/experiment-a-internal.json) |
| Which models were frozen for B? | On 75,946 model-selection rows, T1 achieved its highest malicious average precision (**0.978709**) at **C = 10**. T2 attained its lowest validation binary cross-entropy (**0.118248**) at **epoch 5** of 20. | [Candidate scores, epoch history and hashes](evidence/experiment-b-selection.json) |
| Did the internal partitions share domains? | The four partitions contain 779,923 URLs. All six pairwise intersections of domain groups were empty. | [Split manifest](evidence/b-split-manifest.json) · [Overlap audit](evidence/hufs-w1-w3-result.json) |
| Why train on CPU? | On the same 50,000-row pilot at batch size 128, the second epoch took **17.35 s on CPU** and **74.15 s on a Tesla T4**. These are training times. | [Pilot measurements](evidence/hufs-w1-w3-result.json) |
| Did the smoke checkpoint survive restoration? | Three verification inputs produced identical decisions and a maximum absolute benign-score difference of zero after restoration. | [Restoration record](evidence/w4-run-observation.json) |

The gate-selection run froze **τ = 0.10**. On 86,371 gate-selection URLs, the cascade missed **291 additional malicious URLs out of 37,440** (0.7772 percentage points of recall) and called the GRU **61.48%** of the time. Median-of-mean single-request latency fell from **389.92 ms to 241.47 ms**. Independent archive verification reproduced the threshold from eight candidates and five timing runs per eligible candidate. A separate replay verified all ten functional requirements against the frozen artifacts and instrumented model calls. [Functional checks](evidence/experiment-b-functional-checks.json) · [Gate-selection evidence](evidence/experiment-b-gate.json) · [Evaluation procedure](docs/reproduction.md#frozen-policy-evaluation)

The frozen gate reduced single-request latency by **39.76%** on the internal test and **53.83%** on the all-malicious external cohort. The primary recall constraint failed in both. The cascade missed **1,008** additional malicious URLs internally (**1.4889 percentage points**) and **825** externally (**1.4017 points**). External malicious recall fell from **10.29%** with T2 alone to **8.88%** with the cascade. Among scheme-less malicious inputs in the internal test, 14.26% exited early and 6.09% were additional misses relative to T2. The additional-miss rate was higher without an explicit scheme internally and higher with an explicit scheme externally (6 of 81 malicious inputs). [Final aggregate evidence and digests](evidence/experiment-b-final.json) · [Subgroup counts and feature audit](docs/report.md#error-groups-and-representation-collisions)

## Experimental design

| | A · Upstream reproduction | B · Cascade evaluation |
| --- | --- | --- |
| Data | Upstream preprocessing and a stratified 80/20 split with seed 42 | Domain-disjoint training (470,281), model selection (75,946), gate selection (86,371) and internal test (147,325) |
| Model selection | Character 3-grams, vocabulary capacity 10,000, sequence length 50, embedding size 16, GRU size 16, batch size 128 and 20 epochs | Fit the scaler and vocabulary on training data. Select T1 by malicious average precision and T2 by validation binary cross-entropy. |
| Evaluation | Score the internal validation set using A's weights and vocabulary | Compare always-benign, T1 alone, T2 alone and the cascade. Time eligible gates whose malicious recall loss is at most one percentage point relative to T2. |

The independent external cohort contains **58,858 malicious URLs** after overlap exclusion. It supports an estimate of malicious recall. Its benign denominator is zero, so the false-positive rate is undefined. [Data audit](evidence/hufs-w1-w3-result.json) · [Timing harness](urlcascade/benchmark.py)

## Run the local checks

From the repository root, run the routing, score-boundary and partition checks with Python 3.10. The basic suite runs offline. The upstream parity and NumPy-dependent tests run when their dependencies are available.

```bash
python3.10 -m unittest discover -s tests -v
```

The reproduction guide covers source verification, notebook order, frozen archive validation and offline prediction. [Reproduction guide](docs/reproduction.md)
