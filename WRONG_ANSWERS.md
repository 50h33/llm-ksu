# 기말고사 오답 노트

## F1-01 Bahdanau 어텐션 계산 (단원 1-1)

**문제**
- 인코더 hidden state $h_1=[2,0]$, $h_2=[0,2]$, $h_3=[1,1]$, 디코더 직전 상태 $s=[1,0]$, 점수는 내적.
- $e^2 \approx 7.39$, $e^1 \approx 2.72$, $e^0 = 1$
1. $e_1, e_2, e_3$ 2. $\alpha_1, \alpha_2, \alpha_3$ (소수 둘째 자리) 3. 문맥 벡터 $c$ 4. 가장 크게 참조한 위치와 어텐션 없는 Seq2Seq와의 차이

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-02)**: (1) 2, 0, 1 (2) 0.67, 1, 0.73 (3) [2.07, 2.73] (4) h2를 가장 많이 참고. 마지막 메모만 받는 것이 아니라 가중치를 참고하여 받을 수 있다.

**정답**
1. $e = [2, 0, 1]$ (정답)
2. exp 값 $[7.39,\ 1,\ 2.72]$, 합 $11.11$ → $\alpha = [0.67,\ 0.09,\ 0.24]$
3. $c = 0.67[2,0] + 0.09[0,2] + 0.24[1,1] = [1.58,\ 0.42]$
4. $h_1$ (점수 최대, $\alpha_1 = 0.67$). 어텐션이 없으면 디코더는 마지막 hidden state 하나로 고정된 $c$를 받는다. 어텐션이 있으면 매 디코더 단계마다 모든 인코더 상태를 보고 그 단계에 맞는 $c_i$를 새로 만든다.

**해설 (오개념)**
- softmax는 **모든 exp 값을 같은 분모(전체 합)로 나눠야** 한다. $\alpha_2 = 1$은 $e^0$을 나누지 않은 값이고, $\alpha_3 = 0.73$은 분모를 다르게 잡은 값이다. 결과 합이 $2.40$으로 1을 넘었다. **α의 합이 1인지 검산**하면 잡을 수 있다.
- 3번은 방법(가중합)은 맞고, 2번의 α가 틀려서 값이 틀렸다.
- 4번 "가장 많이 참고한 위치"는 **점수가 가장 큰 위치**와 같다. softmax는 순서를 바꾸지 않는다.

**상태**: 유사 문제 F1-01b 재풀이(2026-12-02)에서 softmax 분모 오류 보완 확인. 같은 문제에서 문맥 벡터 첫째 칸 계산 실수(0.94를 2.93으로)와, 숫자가 큰 벡터의 점수가 0인 이유(쿼리와 직교)를 설명하지 못한 점이 남음. 둘 다 해설로 보완함.

</details>

## F1-02 (4번) 어텐션의 해석 가능성 (단원 1-2)

**문제**: 어텐션의 장점 중 "해석 가능성"이란 무엇을 보고 무엇을 알 수 있다는 뜻인가?

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-02)**: 모르겠음. α가 가중치인지 질문함 (도움 요청).

**정답**: 어텐션 가중치 α(어텐션 분포)를 보면 디코더가 각 출력 단어를 만들 때 원문의 어느 단어에 집중했는지 알 수 있다. 즉 출력 단어와 원문 단어의 정렬(alignment)을 볼 수 있다. 정렬을 따로 학습시키지 않았는데 네트워크가 스스로 학습하고, 별도 비용 없이 얻는다.

**해설**: α는 점수 e에 softmax를 씌운 어텐션 가중치다. 출력 단어 하나마다 원문 단어 수만큼 있고 합이 1이다. 출력 단어별로 쌓으면 표가 되고, 행마다 가장 큰 값이 그 단어를 만들 때 집중한 원문 단어다.

**같은 문제의 미응답 부분 (오답 아님)**: 2-1 학습 시 문제는 그래디언트 소실로 인한 장거리 의존성 학습의 어려움이다. 3-2 역방향 RNN을 쓰는 이유는 h_j에 뒤쪽 문맥을 담기 위해서다.

**상태**: 유사 문제 F1-02b 재풀이(2026-12-02)에서 전부 정답. 보완 완료.

</details>

## F1-03 (1번) 셀프 어텐션 계산 (단원 1-3)

**문제**: 단어 3개 $x_1=[1,0]$, $x_2=[0,1]$, $x_3=[1,1]$, $q=k=v=x$. 근삿값 $e^2 \approx 7.39$, $e^1 \approx 2.72$. 단어 3의 결과 $output_3$를 점수, 비율(합 검산 포함), 섞기 순서로 구하라.

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-02)**: 점수 1, 1, 2. 비율 0.24, 0.24, 0.66 (합이 넘지만 반올림 때문인 듯). 섞기 [0.9, 0.9].

**정답**: 점수 $[1, 1, 2]$, 분모 $2.72 + 2.72 + 7.39 = 12.83$, $\alpha = [0.21, 0.21, 0.58]$, $output_3 = [0.79, 0.79]$

**해설 (오개념)**
- 분모로 F1-01의 합 11.11을 그대로 썼다. 분모는 매 문제의 exp 값을 직접 더해서 구한다. (F1-01에 이어 softmax 분모 오류 재발)
- 반올림 오차는 값 하나당 최대 0.005다. 값이 3개면 합의 오차는 최대 0.015다. 합 1.14는 반올림이 아니라 계산 오류다.
- 섞기 방법은 맞았다.

**상태**: 유사 문제 F1-03b 재풀이(2026-12-02)에서 분모를 이번 문제 값으로 맞게 구함. 보완 완료. 반올림 대신 버림하는 습관은 남아 있음.

</details>

## F1-04 (3번) 위치 임베딩 코드의 shape과 max_len (단원 1-4)

**문제**: 실습 코드에서 `max_len = 20`, `embedding_dim = 64`이다. (b) 배치 크기 2, 길이 4인 입력 `x`에서 `h = self.token_embedding(x) + self.position_embedding(positions)`의 shape은? (c) 길이 25인 문장을 넣으면 왜 문제가 되는가?

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-02)**: (b) 모르겠음 (도움 요청). (c) max_len이 20이라서.

**정답**
- (b) `[2, 4, 64]`. `x` `[2, 4]` → token_embedding `[2, 4, 64]`, positions `[1, 4]` → position_embedding `[1, 4, 64]`, 더할 때 broadcasting으로 `[2, 4, 64]`.
- (c) 위치 임베딩 표에는 위치 0~19의 벡터만 있다. 위치 20~24는 꺼낼 수 없다. 학습된 절대 위치 임베딩은 학습 범위 밖으로 외삽할 수 없다.

**해설**
- `nn.Embedding`은 입력 shape 뒤에 d를 붙인다.
- 크기 1인 차원은 더할 때 상대 크기로 늘어난다(broadcasting).
- (c)는 원인(max_len)만 쓰고 결과(위치 벡터가 없음)와 개념(외삽 불가)을 쓰지 않았다.

**상태**: 유사 문제 F1-04b 재풀이(2026-12-02)에서 shape과 외삽 불가 설명 전부 정답. 보완 완료.

</details>

## F1-05 (3, 4번) 마스크 후 softmax, FFN 파라미터 수 (단원 1-5)

**문제**
- 3번: 단어 3개 문장에서 단어 1(0번부터 셈) 행의 점수가 $[2, 0, 5]$이다. causal mask를 적용한 뒤 softmax 결과 α를 구하라. ($e^2 \approx 7.39$, $e^0 = 1$)
- 4번: `embedding_dim = 32`, `ff_dim = 64`일 때 `self.ffn = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32))`의 파라미터 수는?

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-02)**: 3번, 4번 모두 모르겠음 (도움 요청).

**정답**
- 3번: key2가 미래(열 번호 > 행 번호)라서 가린다. $[2, 0, -\infty]$ → exp $[7.39, 1, 0]$ → 분모 $8.39$ → $\alpha \approx [0.88, 0.12, 0]$
- 4번: $(32 \times 64 + 64) + (64 \times 32 + 32) = 2112 + 2080 = 4192$

**해설**
- 마스크는 행 하나씩 적용한다. 행 번호보다 큰 열이 미래다. $e^{-\infty} = 0$이라서 가린 칸의 α는 정확히 0이다. 점수가 커도 미래면 버린다.
- `nn.Linear(in, out)`의 파라미터 수는 $in \times out + out$이다. ReLU는 파라미터가 없다.

**상태**: 유사 문제 F1-05b에서도 1번 마스킹은 도움 요청(문제 뜻, 즉 점수 행렬의 행 개념에서 막힘), 2(a)는 bias 누락. F1-05b 항목 참고. 이후 F1-05c에서 보완 완료.

</details>

## F1-05b 마스크 후 softmax, Linear 파라미터 수 재확인 (단원 1-5)

**문제**
- 1번: "i want chinese food"(0~3번) 문장에서 단어 2(chinese) 행의 점수가 $[1, 3, 2, 4]$이다. causal mask(`diagonal=1`)를 적용한 뒤 softmax로 α를 구하라. ($e^1 \approx 2.72$, $e^2 \approx 7.39$, $e^3 \approx 20.09$)
- 2번: (a) `nn.Linear(16, 48)`의 파라미터 수 (b) `embedding_dim = 16`, `ff_dim = 48`인 `self.ffn` 전체의 파라미터 수

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-02)**: 1번 모르겠음(문제 뜻부터 막힘, 행 보충 설명 후 풀이 요청). 2(a) 768. 2(b) 미응답 후 풀이 요청.

**정답**
- 1번: 3번(food)이 미래 → $[1, 3, 2, -\infty]$ → exp $[2.72, 20.09, 7.39, 0]$ → 분모 $30.20$ → $\alpha \approx [0.09, 0.67, 0.24, 0]$, 합 1.00
- 2(a): $16 \times 48 + 48 = 816$
- 2(b): $816 + (48 \times 16 + 16) = 816 + 784 = 1600$

**해설**
- "단어 i의 행"은 단어 i가 문장의 모든 단어에게 매긴 점수 목록이다. 1-3에서 구한 단어 3의 점수 $[1, 1, 2]$도 행 하나였다.
- 마스크는 자기 번호까지만 보고 뒤 번호를 가린다. 점수가 커도 미래면 버린다.
- 768은 weight만 센 값이다. bias(출력 크기만큼)를 더해야 한다.

**상태**: 복습 문제 F1-05c(want 행 마스킹, FFN 552) 재풀이(2026-12-02)에서 전부 정답. 보완 완료.

</details>

## F1-06 KQV 행렬 계산, matmul shape, bias=False 파라미터 수 (단원 1-6)

**문제**
1. $X = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}$, $Q = \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix}$, $K = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$로 점수 행렬 $XQ(XK)^T$를 구하라.
2. `h`의 shape이 `[8, 10, 32]`, Q, K, V는 `nn.Linear(32, 32, bias=False)`, `self.output`은 `nn.Linear(32, 500)`이다. `K.transpose(-2, -1)`, `scores = torch.matmul(Q, K.transpose(-2, -1))`, `context = torch.matmul(softmax(scores), V)`, `logits = self.output(context)`의 shape은?
3. `nn.Linear(32, 32, bias=False)`의 파라미터 수는?

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-02)**: (1) $\begin{bmatrix} 4 & 0 \\ 0 & 1 \\ 4 & 1 \end{bmatrix}$ (2) `[8, 32, 10]`, `[8, 32, 32]`, `[8, 32, 10]`, `[8, 32, 500]` (3) 모르겠음 (도움 요청)

**정답**
1. $XQ = \begin{bmatrix} 2 & 0 \\ 0 & 1 \\ 2 & 1 \end{bmatrix}$, $(XK)^T = X^T$, 점수 행렬 $\begin{bmatrix} 2 & 0 & 2 \\ 0 & 1 & 1 \\ 2 & 1 & 3 \end{bmatrix}$
2. `[8, 32, 10]`, `[8, 10, 10]`, `[8, 10, 32]`, `[8, 10, 500]`
3. $32 \times 32 = 1024$

**해설 (오개념)**
- 1번 답은 $XQ$에 $Q$를 한 번 더 곱한 값이다. 점수 행렬은 단어 수 $T$에 대해 $T \times T$($3 \times 3$)여야 한다. shape만 확인해도 잡을 수 있다.
- 2번은 matmul shape 규칙 $(m \times n)(n \times p) = m \times p$를 적용하지 못하고 길이(10)와 d(32)의 자리를 바꿨다. `transpose`는 K에만 적용되고, scores는 항상 `[B, T, T]`다.
- 3번은 `bias=False`면 bias가 없어서 $in \times out$만 센다.

**상태**: 복습 문제 F1-06b 재풀이(2026-12-02)에서 점수 행렬과 matmul shape은 전부 정답으로 보완 완료. bias=False 파라미터 수는 Linear(16, 16)을 1024로 답해 한 번 더 틀림(정답 256, 계산 실수로 보임). bias가 있는 Linear(16, 200)의 3400은 정답.

</details>

## F1-07 (3) nn.MultiheadAttention 파라미터 수 (단원 1-7)

**문제**: `nn.MultiheadAttention(embed_dim=32, num_heads=8, batch_first=True)`의 파라미터 수를 구하라. (모듈 안에는 query, key, value용 $d \times d$ 행렬 세 개와 bias, 출력 행렬 `nn.Linear(d, d)`가 있다. $d$는 단어 벡터 크기)

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-02)**: 5140

**정답**: $4d^2 + 4d = 4 \times 1024 + 4 \times 32 = 4096 + 128 = 4224$

**해설**: 단어 벡터 크기 $d \times d$ 행렬 4개(query, key, value, 출력)와 bias $d$개씩 4묶음. head 수는 파라미터 수에 들어가지 않는다. 5140이 나온 계산 경로는 확인하지 못했다.

**상태**: 복습 문제(embed_dim 16, num_heads 2) 재풀이(2026-12-02)에서 1088로 정답. 보완 완료.

</details>

## F1-08 인코더 블록과 디코더 블록의 차이 (단원 1-8)

**문제**: Transformer에서 디코더 블록에는 있고 인코더 블록에는 없는 것 두 가지를 쓰라.

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-02)**: Masked Multi-Head Attention, Add & Norm

**정답**: (1) 미래를 가린 Masked Multi-Head Attention (2) 인코더 출력을 보는 Multi-Head Attention (query는 디코더, key와 value는 인코더 출력)

**해설**: Add & Norm은 인코더 블록에도 있다. 어텐션이나 FFN 뒤에 항상 붙는 단계다. 디코더 블록 순서는 Masked MHA, Add & Norm, 인코더 출력을 보는 MHA, Add & Norm, Feed Forward, Add & Norm이다.

**상태**: 복습 문제(디코더 둘째 어텐션의 query, key, value 출처) 재풀이(2026-12-02)에서 정답. 보완 완료.

</details>

## HW5-01 언어 모델의 입력과 정답 만들기 (06_hw5.ipynb)

**문제**: 아래 코드에서 문장이 "find a restaurant"이고 `MAX_LEN`이 5일 때 `x`와 `y`를 단어로 쓰라.

```python
ids = [BOS_ID] + [단어 번호들] + [EOS_ID]
x = ids[:-1]
y = ids[1:]
x = x[:MAX_LEN]
y = y[:MAX_LEN]
padding = MAX_LEN - len(x)
x = x + [PAD_ID] * padding
y = y + [PAD_ID] * padding
```

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-02)**: x = [<bos>, find, a, restaurant, <pad>, <pad>], y = [find, a, restaurant, <eos>, <pad>, <pad>]

**정답**: x = [<bos>, find, a, restaurant, <pad>], y = [find, a, restaurant, <eos>, <pad>]

**해설**: 한 칸 당기기는 맞았다. `padding = MAX_LEN - len(x) = 5 - 4 = 1`이라 `<pad>`는 하나만 붙는다. 예시 문제(MAX_LEN 6)의 pad 개수를 그대로 쓴 것으로 보인다. 조건의 숫자를 문제마다 다시 확인해야 한다(softmax 분모 재사용과 같은 유형의 실수).

**상태**: 복습 문제("i want korean food", MAX_LEN 7) 재풀이(2026-12-02)에서 정답. 보완 완료.

</details>

## HW5-02 causal mask에서 한 위치가 참조할 수 있는 단어 (06_hw5.ipynb)

**문제**: 입력 문장은 `<bos> i would like korean`(토큰 5개, `<pad>` 없음)이다. causal mask는 `torch.triu(..., diagonal=1)`로 만들고 `masked_fill`로 음의 무한대를 채운다. `like` 위치에서 참조할 수 있는 단어를 모두 쓰라.

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-06)**: 모르겠어 (같은 문제의 (1) 정확히 0인 칸 수는 10개로 정답)

**정답**: `<bos>`, `i`, `would`, `like`

**해설**: `like`는 번호 3이라 넷째 행이다. 마스크 넷째 행은 [F, F, F, F, T]이고 False 칸만 볼 수 있다. `diagonal=1`이라 대각선(자기 자신)은 막히지 않는다. 즉 문장 맨 앞부터 자기 자신까지 보고, 뒤에 오는 단어만 못 본다.

**상태**: 복습 문제(`<bos> can you find a chinese`, `find` 위치) 재풀이(2026-12-06)에서 `<bos>`, `can`, `you`, `find`로 정답. 보완 완료.

</details>

## C1-01 위치 임베딩 forward 코드 작성 (단원 1 누적 복습)

**문제**: `__init__`에 단어 표 `self.token_embedding`, 위치 표 `self.position_embedding`이 있다. `forward(self, x)`에서 `x`는 `[batch, seq_len]` 단어 번호 텐서다. 위치 번호 `positions`를 `[1, seq_len]` 모양으로 `x`와 같은 장치에 만들고, 단어 벡터와 위치 벡터를 더한 `h`를 구하는 코드를 쓰라.

<details>
<summary>내 답변과 정답, 해설</summary>

**내 답변 (2026-12-06)**: 모르겠어

**정답**

```python
batch_size, seq_len = x.shape
positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
h = self.token_embedding(x) + self.position_embedding(positions)
```

**해설**: 단어 벡터는 `x`를 표에 넣으면 되지만 위치 번호는 직접 만들어야 한다. 길이(`x.shape`) → 번호(`torch.arange`, 장치는 `x.device`) → 모양 `[1, seq_len]`(`unsqueeze(0)`) → 더하기(브로드캐스팅) 순서. 처음 해 보는 코드 작성 문제라 시작점을 찾지 못한 것으로 보인다.

**상태**: 복습 문제(이름을 바꾼 빈칸 채우기) 재풀이(2026-12-06)에서 shape, arange, unsqueeze, pos로 정답. 빈칸 수준은 보완 완료, 통째로 쓰기는 누적 복습 때 다시 확인.

</details>
