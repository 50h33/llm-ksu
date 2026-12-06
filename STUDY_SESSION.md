# 마스크 코드 직접 써 보기

## 맥락

위치 임베딩 빈칸 문제는 네 개 모두 정답이었어요.\
어텐션과 Transformer 단원 누적 복습에서 이번에는 마스크 코드를 써 봐요.\
마스크는 어텐션 점수에서 보면 안 되는 칸을 가리는 장치예요. 수업 코드에는 두 종류가 있어요.\
미래 단어를 가리는 causal mask와, 길이를 맞추려고 붙인 `<pad>`를 가리는 padding mask예요.

---

```python
causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(causal_mask, float('-inf'))
```

`torch.ones(seq_len, seq_len, dtype=torch.bool)`은 전부 True인 정사각 행렬이에요.\
`torch.triu(..., diagonal=1)`은 대각선 바로 위부터 오른쪽 위만 남기고 나머지를 False로 바꿔요.\
`masked_fill(마스크, 값)`은 마스크가 True인 칸을 그 값으로 채운 새 텐서를 돌려줘요.\
변수 이름은 인과라는 뜻의 causal이에요. 철자가 비슷한 casual(평상시의)과 헷갈리지 않게 조심해요.

`scores`는 `[batch, seq_len, seq_len]`, 마스크는 `[seq_len, seq_len]`이에요.\
마스크가 배치 크기만큼 자동으로 늘어나서 모든 문장에 같은 마스크가 적용돼요.

---

```python
padding_mask = (x == PAD_ID).unsqueeze(1)
scores = scores.masked_fill(padding_mask, float('-inf'))
```

`x == PAD_ID`는 `x`의 칸마다 `<pad>`인지 비교해서 True, False를 담은 `[batch, seq_len]`을 만들어요.\
`unsqueeze(1)`로 가운데에 차원을 붙여 `[batch, 1, seq_len]`으로 만들어요.\
가운데 1은 query 행 개수만큼 늘어나요. 그래서 모든 행에서 `<pad>` 열이 가려져요.\
즉 어떤 단어도 `<pad>`를 참조하지 못하게 돼요.

---

```python
attention_weights = F.softmax(scores, dim=-1)
```

두 마스크를 모두 적용한 뒤 마지막 차원(key 방향, 한 행)으로 softmax를 해요.\
음의 무한대 칸은 가중치가 정확히 0이 돼요.

---

## 예시 문제

배치 1, 문장 길이 3이고 `x = [[5, 7, 0]]`, `PAD_ID = 0`이에요.\
`padding_mask = (x == PAD_ID).unsqueeze(1)`의 값과 shape을 구하세요.

### 풀이

1. `x == 0` → `[[False, False, True]]`, shape `[1, 3]`
2. `unsqueeze(1)` → `[[[False, False, True]]]`, shape `[1, 1, 3]`
3. 3×3 점수 행렬의 세 행 모두에 적용돼서 셋째 열(`<pad>`)이 가려져요.

## 문제

빈칸 (a)~(e)를 채우세요. 그리고 (f)에 답하세요.

```python
causal_mask = torch.__(a)__(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=__(b)__)
scores = scores.__(c)__(causal_mask, float('-inf'))
padding_mask = (x __(d)__ PAD_ID).unsqueeze(__(e)__)
scores = scores.masked_fill(padding_mask, float('-inf'))
```

(f) 배치 크기 2, 문장 길이 5일 때 `padding_mask`의 shape
