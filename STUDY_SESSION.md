# 어텐션 가중치 뽑아내기

## 맥락

입력과 정답 만들기 복습 문제는 정답이었어요. `<pad>` 2개로 길이 7을 정확히 맞췄어요.\
이번에는 과제 노트북 `06_hw5.ipynb`의 핵심인 어텐션 가중치를 뽑아내는 코드예요.\
어텐션 가중치는 softmax를 거친 뒤의 값으로, 각 단어가 다른 단어를 얼마나 보는지를 나타내요.

## 과제 코드

과제는 수업의 `AttentionLanguageModel`을 조금 고쳐서 가중치를 밖으로 꺼내요.

```python
return logits, attention_weights
```

`forward`의 마지막 줄이에요. 원래는 `logits`만 돌려줬는데, 어텐션 가중치도 함께 돌려주도록 고쳤어요.\
그래서 모델을 호출하면 반환값이 두 개예요.

---

```python
sentence = "<bos> i want chinese"
tokens = sentence.split()
input_ids = [word_to_id[word] for word in tokens]
```

문장을 띄어쓰기로 나눠 토큰 4개를 만들고, 각 토큰을 번호로 바꿔요. 결과는 번호 4개짜리 리스트예요.

---

```python
x = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
```

리스트를 텐서로 바꾸면 shape이 `[4]`예요. 모델은 `[batch, seq_len]` 모양의 입력을 받아요.\
그래서 `unsqueeze(0)`으로 맨 앞에 배치 차원을 붙여 `[1, 4]`로 만들어요.

---

```python
attention_model.eval()
with torch.no_grad():
    logits, attention_weights = attention_model(x)
```

`eval()`은 모델을 평가 모드로 바꿔요. `torch.no_grad()`는 이 안에서 그래디언트를 계산하지 않게 해요.\
학습이 아니라 결과만 볼 때 쓰는 조합이에요. 반환값 두 개를 변수 두 개로 받아요.

---

## 예시 문제

아래 코드에서 `input_ids`는 번호 4개짜리 리스트예요. 어휘 수는 33이에요.\
`x`, `logits`, `attention_weights`의 shape을 구하세요.

```python
x = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
logits, attention_weights = attention_model(x)
```

### 풀이

$$
\begin{aligned}
\texttt{x} &: [1,\ 4] \quad (\text{문장 1개, 토큰 4개}) \\
\texttt{logits} &: [1,\ 4,\ 33] \quad (\text{토큰마다 어휘 33개의 점수}) \\
\texttt{attention\_weights} &: [1,\ 4,\ 4] \quad (\text{문장 1개, query 위치 4개, key 위치 4개})
\end{aligned}
$$

`logits`의 33은 문장 길이가 아니라 어휘 수예요.

## 문제

아래 코드에서 `input_ids`는 번호 6개짜리 리스트예요. 어휘 수는 50이에요.\
`x`, `logits`, `attention_weights`의 shape을 쓰세요.

```python
x = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
logits, attention_weights = attention_model(x)
```
