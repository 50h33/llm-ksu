# 기말고사 공부 진도

## 최신 상태 (2026-12-01)

- 시험 범위(사용자 전달): LSTM 이후부터 끝까지. 즉 `06_transformer.md` 477행 `# 어텐션(Attention)`부터 9주차 자료까지.
- 시험 형식, 날짜, 오픈북 여부: 미확인.
- 자료에 남은 출제 단서
  - `06_transformer.md` 750행: "시험에는 그림 넣기가 어려우므로 수식 공부하기" (셀프 어텐션 블록).
  - `08_09_llm.md` 313행: LoRA 적용 위치 부분에서 교수님이 시험 얘기를 하심.
- 현재 위치: 단원 1-1 Seq2Seq 병목과 Bahdanau 어텐션. 설명과 풀이 예시 제공 후 확인 문제 F1-01 출제, 답변 대기.

## 전체 지도

| 단원 | 자료 | 핵심 |
|---|---|---|
| 1. 어텐션과 Transformer | `06_transformer.md` 477행~, `06_transformer.ipynb`, `06_hw5.ipynb` | Seq2Seq 병목, Bahdanau 어텐션(e, α, c), BiRNN, RNN 한계, 셀프 어텐션, 위치 표현 4가지와 학습된 위치 임베딩, FFN 비선형성, 미래 마스킹, KQV 행렬 계산, √d 스케일링, multi-head, residual, LayerNorm, 실습 코드 shape와 마스크, 파라미터 수 |
| 2. LLM 기초 | `07_llm.md`, `07_prellm.ipynb` | N-gram 문제점과 해결 흐름, 창발 능력, zero/one/few-shot, BPE, byte BPE, WordPiece, base와 instruct, PLM 3유형, BERT(MLM 80-10-10, NSP), 실습: 토큰화, Qwen 구조, logits에서 top-k, 수동 생성 |
| 3. LLM 미세 조정 | `08_09_llm.md`(08/09 PDF 번역), `09_LLM_FT.ipynb`, `08_hw6.ipynb`, `09_hw7.ipynb` | 학습 생명주기, 미세 조정 이유, 데이터 양과 과적합, full FT와 PEFT, prompt tuning, LoRA(파라미터 계산, 적용 위치), QLoRA와 NF4, 실습: 채팅 템플릿, decoding, SFT 데이터셋, LoRA 학습, GPU 메모리 |

단원 2, 3은 시작할 때 모든 자료를 세부 확인한다.

## 문제 기록

### F1-01 Bahdanau 어텐션 계산 (답변 대기)

- 조건: 인코더 hidden state h1=[2,0], h2=[0,2], h3=[1,1], 디코더 직전 상태 s=[1,0], 점수는 내적(단순화), e^2≈7.39, e^1≈2.72.
- 문제: (1) e1, e2, e3 (2) α (3) 문맥 벡터 c (4) 가장 크게 참조한 인코더 위치와, 어텐션 없는 Seq2Seq와 비교한 c의 차이.
