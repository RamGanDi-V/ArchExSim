# 비전 타워 적응 최소 실행 계획 (v1, 2026-12-11)

## 1. 가설 하나
**H: Qwen3-VL-2B의 비전 타워를 v5 기준별 설명으로 LoRA 적응시키면, 기준 문장을 조건으로 건 DIOR이 실제 사진의 "겉보기가 비슷한 후보" 안에서 특징을 공유하는 건물을 더 잘 가려낸다 (F1 상하부 매스 분리, F2 띠창의 후보 내 AUC 상승). 이때 합성 파일럿의 범주 안 성능과 불변성은 유지된다.**

다른 두 후보를 주 가설로 삼지 않은 이유
- 판례 what-if의 간극 축소: 웨이브온 편집 대부분이 실패했고 제대로 바뀐 편집은 W-R2 하나라서, 점수가 움직여도 편집 품질과 방법 효과를 가를 수 없어요. 보조 지표로만 둡니다.
- 점수 폭 확대 (지금 약 0.01): AUC는 순위만 보므로 폭은 결과를 바꾸지 않고, 폭은 학습 없이 보정(온도, 아핀)으로 고칠 수 있어요. `spread_std`, `pos_neg_gap`으로 기록만 합니다.

## 2. 설계 (팔 3개)
| 팔 | 무엇 | 왜 |
|---|---|---|
| base | 학습 없음 (`dior-adapt:base:0` = DIOR-2B 그대로, 스모크에서 원래 DIOR과 차이 0.0 확인) | 출발점 |
| crit | 프롬프트가 기준을 말함 ("Describe the windows and doors of this building in one sentence.") → 그 범주의 v5 문장 | 가설의 처치 |
| generic | 같은 이미지, 같은 문장, 프롬프트만 "Describe this building in one sentence." | 대조군: "건물 사진을 더 본 효과"와 "기준을 쓰게 된 효과"를 가름 |

- 데이터: AD_outdoor_imgs 중 3,000장 (프로젝트 단위로 검증 분리), 이미지당 범주 2개, L1·L2 문장 → 6,000예. 시드 0.
- 학습: LoRA r16 (24개 비전 블록 전부의 qkv, proj, fc1, fc2), LLM과 merger는 고정, LLM 자신의 다음 토큰 손실, lr 1e-4, 배치 8, 1 에폭, 512px.
- 망각 대책: 어댑터 이득 g를 0, 0.25, 0.5, 1로 바꿔 평가 (LoRA에서는 WiSE-FT 가중치 보간과 정확히 같음). g=0이 원래 모델이므로 언제든 되돌아올 수 있어요.

## 3. 조사 문서 권고와의 긴장
12-09 조사 문서는 "VLM 안의 ViT 튜닝은 비추천"이었어요 (Prismatic VLMs: VLM 학습 중 비전 백본을 같이 풀면 성능이 떨어짐). 이번 설계가 다른 점과 남는 위험:
- 다른 점: 전체 미세조정이 아니라 r16 LoRA, LLM은 고정, 손실이 LLM 자신의 다음 토큰 손실이라 바뀐 시각 토큰이 LLM이 읽을 수 있는 형태로 남도록 압력이 걸림, g로 강도를 연속 조절.
- 남는 위험: DIOR은 마지막 토큰 상태라 시각 토큰의 작은 변화에도 순위가 흔들려요. 스모크에서 무작위에 가까운 2스텝 어댑터만으로 질의 1개의 AUC가 0.64 → 0.77로 바뀌었어요. 그래서 효과 판정은 generic 팔과 비교하고, 임베딩 이동량(`cos_to_ref`)과 합성 범주 안 성능을 같이 봅니다.
- 조사 문서의 주 권고(별도 SigLIP2 인코더 + LoRA)는 폐기가 아니라 이 실험이 실패할 때의 다음 후보예요.

## 4. 실행 (Colab L4, 약 2.5~3시간, 순서대로)
노트북에서 (Drive 동기화 폴더가 보이는 곳):
```
python -m archexsim.adapt.jobs --runner "G:\My Drive\archexsim\runner_l4" --catpilot-data /content/drive/MyDrive/<catpilot 데이터 폴더>
```
| 작업 | 내용 | 시간(추정) |
|---|---|---|
| adapt-v1-00-base | 학습 전 후보 세트 평가: DIOR-2B, DINOv2, CLIP | ~15분 |
| adapt-v1-01-crit | crit 학습 | ~45분 |
| adapt-v1-02-generic | generic 학습 | ~45분 |
| adapt-v1-03-featset | 학습 후 후보 세트 평가 (base, crit g=0.25/0.5/1, generic g=0.5/1) | ~25분 |
| adapt-v1-04-catpilot | 합성 파일럿 + 불변성, 같은 방법들 (`--catpilot-data`를 줄 때만) | ~30분 |

확인할 경로: `MyDrive/archexsim/data/runs_v5` (아래 어디든 `descriptions.jsonl`을 찾음), `MyDrive/archexsim/data/AD_outdoor_imgs` (이미지 폴더 또는 imgs_*.tar), catpilot 데이터 폴더(잡 0008/0009에서 쓴 경로).
결과: `MyDrive/archexsim/adapt/v1/` (어댑터, examples.jsonl, train_log.jsonl, featset_*), `runner_l4/results/<작업 id>/` (로그와 요약 사본). 시간은 L4 실측 전 추정이에요. 작업 00만 먼저 돌려도 첫 판단(G0)이 나와요.

## 5. 판정 규칙 (미리 정해 둠)
기준 지표: F1·F2 각각 질의별 AUC 평균, base 대비 짝지은 차이와 질의 부트스트랩 95% 신뢰구간.

| 결과 | 해석 | 다음 |
|---|---|---|
| G0: base가 이미 F1·F2 모두 0.7 이상 | 학습 없는 DIOR이 실제 사진에서도 됨. 적응의 여지가 작음 | 방법 기여를 보정·하이라이트 쪽으로. 적응은 보조 |
| crit − base ≥ +0.05, 신뢰구간이 0을 넘고, crit > generic | 기준 조건 적응이 실제 사진에서 효과 있음 (H 지지) | 시드 1 재현 → 이미지 1만 장으로 확대, 판례 what-if 보조 확인 |
| crit ≈ generic > base | 효과는 "건물을 더 본 것"에서 옴 | 기여를 도메인 적응으로 단순화. 기준 조건 학습 목표는 teacher-ask로 바꿔 재시도 |
| crit, generic 모두 base와 차이 없음 (신뢰구간이 0 포함) | H 반증 (이 데이터·규모에서) | v5 범주 설명은 범주 안 정보가 부족하다는 파일럿 결과와 일치. teacher-ask 증류 목표로 한 번 더, 아니면 학습 없는 DIOR을 주 방법으로 |
| 실제 사진은 오르지만 합성 범주 안이 0.05 넘게 떨어지거나 불변성 AUC가 떨어짐 | 망각 | 더 작은 g 선택 (g=0.25/0.5 결과로 판단) |

사전 예측(기록용): v5 문장은 범주 수준이라 crit와 generic의 차이는 작을 가능성이 커요. 그 경우 다음 학습 목표는 teacher-ask(조건별) 설명이에요.

## 6. 한계
- 후보 세트가 작아요: F1 13개 질의 (양성 37 / 음성 181), F2 12개 질의 (43 / 135). 신뢰구간 폭이 ±0.08~0.1이라 0.1 정도 차이만 가려낼 수 있어요. 다른 스레드에서 특징 8~10개로 넓히는 중이며, `evalsets/`에 `set_*.json`을 추가하면 같은 코드로 돌아요.
- 라벨은 Claude 한 명이 붙였고 사람 확인 전이에요 (`evalsets/lookalike_v1/README.md`).
- 학습 이미지는 512px, DIOR 평가는 기존 기준선과 같은 700px이에요.

## 7. 재현성
시드, 모든 인자, git 커밋은 `adapter_config.json`, 학습 예시는 `examples.jsonl`, 검증 분리는 `split.json`에 남아요. 평가 세트와 이미지 목록(CC0/PD, PD12M URL)은 저장소 `evalsets/lookalike_v1/`에 있고 이미지 자체는 커밋하지 않아요. CPU 스모크: `python scripts/adapt_smoke.py` (작은 무작위 모델), `--real` (실제 2B, 2스텝).
