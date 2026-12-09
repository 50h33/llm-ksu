# 시험 직전 복습표

1회독 24개 글에서 답이 되는 것만 모았어요.\
위에서 아래로 한 번 훑고, 맨 아래 "내가 틀렸던 곳"은 두 번 보세요.

---

## 어텐션과 Transformer

### 어텐션 계산 세 줄

$$
e_{ij} = q_i^T k_j, \qquad
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k}\exp(e_{ik})}, \qquad
output_i = \sum_{j}\alpha_{ij} v_j
$$

- 첫째 식은 점수(내적), 둘째 식은 어텐션 가중치(softmax), 셋째 식은 value의 가중합이에요.
- Seq2Seq에서는 디코더 상태가 query, 인코더 hidden state가 key와 value예요.
- 셀프 어텐션에서는 query, key, value가 모두 같은 문장의 벡터예요.
- 어텐션이 없는 Seq2Seq는 벡터 하나에 소스 문장 전체를 담아야 해서 병목이 생겨요.

### 목록 네 개

| 어텐션의 장점 | 이유 |
|---|---|
| 번역 성능 향상 | 디코더가 소스의 특정 부분에 집중해요 |
| 병목 해결 | 디코더가 소스를 직접 봐요 |
| 그래디언트 소실 완화 | 멀리 있는 state로 가는 지름길이 생겨요 |
| 해석 가능성 | 어텐션 분포로 정렬을 따로 학습시키지 않고 얻어요 |

| RNN의 한계 | 결과 |
|---|---|
| 먼 단어끼리 만나려면 O(문장 길이) 단계 | 장거리 의존성을 학습하기 어려워요 |
| 앞 hidden state가 있어야 다음을 계산 | 병렬화할 수 없어요 |

셀프 어텐션은 최대 상호작용 거리가 O(1)이에요.\
BiRNN은 forward와 backward hidden state를 이어 붙여요. 256과 256이면 512예요.

| 셀프 어텐션의 장벽 | 해결책 |
|---|---|
| 순서 개념이 없음 | 입력에 위치 정보를 더해요(첫 번째 층) |
| 비선형성이 없음 | 출력마다 같은 FFN을 적용해요 |
| 미래를 보면 안 됨 | 미래 점수를 -inf로 가려요(가중치 0) |

| 위치 표현 | 장점 | 단점 |
|---|---|---|
| 그냥 세기 | 단순해요 | 숫자가 너무 커져요 |
| 세고 정규화 | 큰 숫자가 없어요 | 문장 길이에 따라 같은 값의 뜻이 달라요 |
| 이진 벡터 | 벡터이고 0과 1 사이예요 | 값이 불연속이에요 |
| 사인파 | 더 긴 문장으로 이어질 수 있어요 | 학습이 안 되고 외삽이 잘 안 돼요 |
| 학습된 절대 위치 | 데이터에 맞게 학습돼요(대부분 사용) | 학습 범위 밖 위치는 못 써요 |

### 행렬로 계산하기

$$
XQ(XK)^T \in \mathbb{R}^{T\times T}, \qquad
\mathrm{softmax}\!\left(\frac{XQ(XK)^T}{\sqrt{d}}\right) XV \in \mathbb{R}^{T\times d}
$$

- 문장 길이가 T, 단어 벡터 크기가 d예요. X, XQ, XK, XV는 모두 T × d예요.
- 점수 행렬은 XQ에 XK의 전치를 곱해요. 수업 코드는 단어 벡터 크기의 제곱근으로 나눠요.
- FFN은 W2 × ReLU(W1 × output + b1) + b2예요.
- multi-head에서 head 하나의 행렬은 (단어 벡터 크기) × (단어 벡터 크기 ÷ head 수)예요.
- head 출력을 이어 붙인 뒤 곱하는 행렬 Y는 (단어 벡터 크기) × (단어 벡터 크기)예요.
- head를 나눠도 계산 부하는 같아요.
- 미래 마스킹 수식은 자기 자신도 가려요. 수업 코드(`diagonal=1`)는 자기 자신을 남겨요.

### 직접 만든 어텐션 모델의 forward

```python
positions = torch.arange(seq_len, device=x.device)
positions = positions.unsqueeze(0)            # [1, seq_len]
h = self.token_embedding(x) + self.position_embedding(positions)
Q = self.query(h); K = self.key(h); V = self.value(h)
scores = torch.matmul(Q, K.transpose(-2, -1)) # [batch_size, seq_len, seq_len]
scores = scores / math.sqrt(self.embedding_dim)
causal_mask = torch.triu(
    torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
    diagonal=1
)                                             # [seq_len, seq_len]
scores = scores.masked_fill(causal_mask, float("-inf"))
padding_mask = (x == cm.PAD_ID).unsqueeze(1)  # [batch_size, 1, seq_len]
scores = scores.masked_fill(padding_mask, float("-inf"))
attention_weights = F.softmax(scores, dim=-1)
context = torch.matmul(attention_weights, V)  # [batch_size, seq_len, embedding_dim]
logits = self.output(context)                 # [batch_size, seq_len, vocab_size]
```

- `x`는 `[batch_size, seq_len]`, `h`와 `Q`, `K`, `V`는 `[batch_size, seq_len, embedding_dim]`이에요.
- `arange`는 array range, `seq_len`은 sequence length, `matmul`은 matrix multiplication이에요.
- `triu`는 triangle upper, `sqrt`는 square root, `dim`은 dimension이에요.

### Transformer 모델

```python
self.attention = nn.MultiheadAttention(
    embed_dim=embedding_dim, num_heads=num_heads, batch_first=True
)
self.ffn = nn.Sequential(
    nn.Linear(embedding_dim, ff_dim), nn.ReLU(), nn.Linear(ff_dim, embedding_dim)
)
self.norm1 = nn.LayerNorm(embedding_dim)
self.norm2 = nn.LayerNorm(embedding_dim)

padding_mask = (x == PAD_ID)                  # [batch_size, seq_len]
attn_output, _ = self.attention(
    h, h, h,
    attn_mask=causal_mask, key_padding_mask=padding_mask, need_weights=False
)
h = self.norm1(h + attn_output)               # residual connection
ff_output = self.ffn(h)
h = self.norm2(h + ff_output)                 # residual connection
logits = self.output(h)                       # [batch_size, seq_len, vocab_size]
```

- 순서는 어텐션, 더하고 정규화, FFN, 더하고 정규화, 출력이에요.
- `attn_mask`는 미래를 가리고, `key_padding_mask`는 padding 토큰을 가려요.
- 돌려주는 값은 어텐션 출력과 어텐션 가중치예요. `need_weights=False`면 가중치는 `None`이에요.
- `attn`은 attention, `ffn`은 feed-forward network, `norm`은 normalization이에요.
- LayerNorm은 평균을 빼고 표준편차로 나눠요. 분산은 (값 - 평균)의 제곱 합 ÷ 칸의 수예요.

### 파라미터 수

| 층 | 파라미터 수 |
|---|---|
| `nn.Embedding(개수, 크기)` | 개수 × 크기 |
| `nn.Linear(입력, 출력)` | 입력 × 출력 + 출력 |
| `nn.Linear(입력, 출력, bias=False)` | 입력 × 출력 |
| `nn.LayerNorm(크기)` | 크기 × 2 |
| `nn.ReLU()` | 0 |

```python
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
```

`numel`은 number of elements예요. `requires_grad`가 `True`인 것만 세면 학습되는 파라미터 수예요.

---

## LLM 기초

| N-gram의 문제점 | 해결 기술 |
|---|---|
| 데이터 희소성 | 단어 임베딩 |
| 고정된 문맥 윈도우 | RNN, LSTM |
| 장거리 의존성 | 어텐션 |
| 순차적 계산 병목 | Transformer |
| 대규모 사전 학습 | LLM |

- 창발적 능력은 작은 모델에는 없고 큰 모델에는 있는 능력이에요.
- 세 유형은 문맥 내 학습(In-context learning), 지시 이행(Instruction following), 다단계 추론(Multi-step reasoning)이에요.
- 예시가 0개면 제로샷, 1개면 원샷, 몇 개면 퓨샷이에요. 모두 기울기 업데이트가 없어요.

### 토큰화

| 방식 | 외울 것 |
|---|---|
| BPE(Byte Pair Encoding) | 가장 자주 나오는 인접 쌍을 병합해요. 정한 어휘 크기까지 반복해요 |
| 바이트 수준 BPE | UTF-8 바이트에서 시작해요. 초기 어휘 256개, 한글 한 글자는 3바이트예요 |
| WordPiece | BERT가 써요. 최장 일치 우선이고 `##`는 단어의 연속이에요 |

$$
\mathrm{Score}(a,b)=\frac{\mathrm{freq}(a,b)}{\mathrm{freq}(a)\times\mathrm{freq}(b)}
$$

- BPE 손 계산은 쌍마다 그 쌍이 들어 있는 단어의 등장 횟수를 모두 더해요.
- 병합 한 번에 어휘 크기가 1 늘어요.
- 바이트 수준 BPE는 GPT-2 이후, Llama 3, Qwen2.5, RoBERTa, BART가 써요. 미등록 토큰이 없어요.

### 기본 LLM에서 지시형 LLM으로

사전 학습(다음 토큰 예측), 지시 미세 조정(SFT), 선택적 선호도 정렬(DPO, RLHF) 순서예요.\
SFT는 Supervised Fine-Tuning이고 지시와 응답 쌍으로 학습해요.

$$
\mathcal{L}_{\mathrm{SFT}}(\theta)=-\sum_{t=1}^{T}\log P_\theta(y_t\mid x,y_{<t})
$$

| | 인코더 전용 | 디코더 전용 | 인코더-디코더 |
|---|---|---|---|
| 대표 모델 | BERT, RoBERTa | GPT, Llama, Qwen | T5, BART |
| 셀프 어텐션 | 양방향 | 인과적 | 인코더 양방향, 디코더 인과적 |
| 크로스 어텐션 | 없음 | 일반적으로 없음 | 있음 |
| 사전 학습 목표 | MLM | 다음 토큰 예측 | 시퀀스 간 노이즈 제거 |
| 강점 | 텍스트 이해 | 텍스트 생성 | 입력에서 출력으로 변환 |
| 작업 | 분류, 개체명 인식 | 채팅, 자동 완성 | 번역, 요약 |

특성 기반 접근은 내부 층을 동결해요(ELMo). 미세 조정 접근은 내부 층을 업데이트해요(BERT, GPT).

### BERT

- 이름은 Bidirectional Encoder Representations from Transformers예요. 인코더 전용이에요.
- MLM(Masked Language Modeling)은 토큰의 15%를 골라 맞히게 해요.
- 고른 토큰의 80%는 `[MASK]`, 10%는 무작위 단어, 10%는 그대로 둬요.
- NSP(Next Sentence Prediction)는 두 문장이 이어지는지 맞혀요. 레이블은 IsNext와 NotNext예요.
- `[CLS]`는 항상 맨 앞에 오고 NSP에 쓰여요. `[SEP]`는 두 문장을 구분해요.
- 어휘는 WordPiece 30,000개이고 최대 길이는 512예요.

| | 층 | 은닉 크기 | 어텐션 헤드 | 파라미터 |
|---|---|---|---|---|
| BERT-base | 12 | 768 | 12 | 1억 1천만 |
| BERT-large | 24 | 1024 | 16 | 3억 4천만 |

### 실습 코드

```python
tokens = tokenizer.tokenize(text)             # 토큰 문자열 리스트
ids = tokenizer.encode(text)                  # 토큰 ID 리스트
tokenizer.decode([token_id])                  # ID를 다시 글자로
inputs = tokenizer(text, return_tensors="pt") # input_ids, attention_mask
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16, device_map="auto"
)
outputs = model(**inputs)
logits = outputs.logits                       # [batch_size, seq_len, vocab_size]
next_logits = logits[0, -1]                   # 마지막 위치, [vocab_size]
probs = torch.softmax(next_logits, dim=-1)
top_probs, top_ids = torch.topk(probs, k=10)
new_ids = torch.cat([inputs["input_ids"], next_id.view(1, 1)], dim=-1)
```

- `"pt"`는 PyTorch예요. `attention_mask`는 1이 유효한 토큰, 0이 padding이에요.
- `topk`는 top k, `cat`은 concatenate예요. `cat` 뒤에는 길이가 1 늘어요.
- Qwen2.5 1.5B는 어휘 151,936개, 임베딩 차원 1,536, Transformer 층 28개예요.

---

## 미세 조정

- 생명주기는 사전 학습, SFT(Instruct), 정렬(RLHF, DPO) 세 단계예요.
- 데이터는 형식과 스타일이면 200~1,000개, 전문 도메인이면 1,000~10,000개 이상이에요.
- 에포크는 보통 2~4가 적절해요. 너무 많으면 과적합이에요.

| 미세 조정을 하는 이유 | 한 줄 |
|---|---|
| 스타일과 페르소나 일관성 | 긴 문맥에서도 캐릭터를 벗어나지 않아요 |
| 복잡한 출력 형식 | 정확한 스키마를 안정적으로 출력해요 |
| 엣지 하드웨어에서의 성능 | 작은 모델이 특정 작업에서 큰 모델만큼 해요 |
| 데이터 프라이버시와 거버넌스 | 민감한 데이터를 자체 환경에 둬요 |
| 프롬프트 압축과 지연 시간 감소 | 프롬프트 길이를 최대 80% 줄여요 |

### 전체 미세 조정의 메모리

| 구성 | 파라미터 하나에 | 파라미터 10억 개(1B)일 때 |
|---|---|---|
| 가중치(16비트) | 2바이트 | 2 GB |
| 기울기(16비트) | 2바이트 | 2 GB |
| 옵티마이저 상태(32비트 두 개) | 8바이트 | 8 GB |
| 합 | 12바이트 | 12 GB |

### PEFT(Parameter-Efficient Fine-Tuning) 세 방법

| 방법 | 하는 일 | 예 |
|---|---|---|
| 선택적(Selective) | 파라미터의 일부만 골라 학습해요 | |
| 재매개변수화(Reparameterization) | 가중치를 저랭크로 표현해요 | LoRA |
| 추가적(Additive) | 학습할 층이나 파라미터를 더해요 | Adapters, Soft prompts |

프롬프트 튜닝은 모델을 동결하고 입력 임베딩 앞에 붙인 soft prompt 벡터만 학습해요.\
학습 파라미터 수는 soft prompt 벡터 수 × 임베딩 차원이에요.

### LoRA(Low Rank Adaptation)

$$
\Delta W = BA, \qquad
A \in \mathbb{R}^{r\times k}, \quad B \in \mathbb{R}^{d\times r}, \qquad
y = W_0x + \frac{\alpha}{r}BAx
$$

- 원래 가중치 W0는 출력 크기 d × 입력 크기 k이고 동결해요. A와 B만 학습해요.
- 학습 파라미터 수는 랭크 r × 입력 크기 k + 출력 크기 d × 랭크 r이에요.
- 768 × 768에 랭크 8이면 12,288개예요. 전체 미세 조정은 589,824개예요(97.9% 감소).
- Qwen2.5는 디코더 블록 28개의 `q_proj`와 `v_proj`에 붙여요. 학습 파라미터는 1,089,536개예요.
- `q_proj`는 query projection, `v_proj`는 value projection이에요.

| 구성 | `target_modules` |
|---|---|
| 최소 구성(첫 단계에 적합) | `q_proj`, `v_proj` |
| Attention만 | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Attention + MLP | 일곱 가지 투영 모두 |

### QLoRA

- QLoRA는 양자화된 사전 학습 LLM + LoRA예요.
- NF4는 4-bit NormalFloat예요. 4비트라서 값이 16가지예요.
- 가중치가 정규분포에 가깝다는 점에 맞춘 비균일 양자화예요.
- 4비트가 되는 것은 동결한 기본 모델 가중치예요. LoRA의 A와 B는 그대로 학습해요.
- 16비트로 4 GB인 가중치는 4비트로 1 GB예요.

### 실습 코드

```python
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
output_ids = model.generate(**inputs, **generation_args)
new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
tokenizer.decode(new_tokens, skip_special_tokens=True)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

labels = input_ids.clone()
labels[:prompt_length] = -100
labels[attention_mask == 0] = -100

lora_config = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none", task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
with model.disable_adapter():
    ...
model.save_pretrained("./qwen_restaurant_lora")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True
)
```

- `messages`의 역할은 `system`, `user`, `assistant`예요.
- `tokenize=False`면 문자열을 돌려줘요. `add_generation_prompt=True`는 assistant 차례 표시를 붙여요.
- `shape[1]`은 입력 토큰 수예요. 그 뒤부터 자르면 새로 만든 토큰만 남아요.
- `do_sample=False`면 항상 확률이 가장 높은 토큰을 골라요.
- `do_sample=True`면 `temperature`, `top_k`, `top_p`로 샘플링해요.
- `pad`는 padding, `eos`는 end of sequence예요.
- `labels`가 `-100`인 자리는 손실에서 빠져요. system, user, padding 자리예요.
- LoRA 출력에 곱하는 값은 `lora_alpha` ÷ `r` = 16 ÷ 8 = 2예요.
- `bnb`는 bitsandbytes예요. `prepare_model_for_kbit_training`은 `get_peft_model`보다 먼저 불러요.

---

## RAG

RAG는 Retrieval-Augmented Generation이에요.

$$
A = \mathrm{LLM}(Q, \mathrm{Retrieve}(Q, D)), \qquad
\cos(q, d) = \frac{q \cdot d}{\lVert q \rVert \, \lVert d \rVert}
$$

- 질문이 Q, 외부 문서 모음이 D, 찾은 문서 조각이 Retrieve(Q, D), 답이 A예요.
- RAG는 모델 가중치를 바꾸지 않고 입력 문맥을 바꿔요.
- 증강 프롬프트는 Instruction, Context, Question 세 부분이에요.

| 단계 | 순서 |
|---|---|
| 문서 인덱싱(offline) | 문서 수집, chunk로 나누기, 임베딩 모델로 벡터화, 벡터 DB에 저장 |
| 검색과 생성(online) | 질문 받기, 같은 모델로 벡터화, 유사도 검색, 증강 프롬프트, LLM이 답 생성 |

| 비교 | RAG | SFT |
|---|---|---|
| 주된 목적 | 최신 사실 지식을 넣어요 | 형식, 행동, 말투, 추론 방식을 바꿔요 |
| 지식의 최신성 | 실시간(벡터 DB만 갱신) | 정적(다시 학습해야 함) |
| 환각 완화 | 높음(찾은 조각과 출처에 근거) | 보통 |
| 비용 | 처음은 낮고 질의마다 높아요 | 처음은 높고 질의마다 낮아요 |
| 지연 시간 | 느려요 | 빨라요 |
| 문맥 창 사용 | 많아요 | 적어요 |

둘은 함께 쓸 수 있어요. LoRA로 답하는 방식을 가르치고, 추론 때 RAG로 최신 문서를 찾아요.

### TF-IDF

$$
\mathrm{TF}(t,d)=\frac{\text{문서 } d \text{에서 단어 } t \text{가 나온 횟수}}{\text{문서 } d \text{의 전체 단어 수}}, \qquad
\mathrm{IDF}(t,D)=\log_{10}\frac{\text{전체 문서 수}}{\text{단어 } t \text{가 들어 있는 문서 수}}
$$

- TF-IDF는 TF × IDF예요. TF는 Term Frequency, IDF는 Inverse Document Frequency예요.
- 질문 벡터에서 어휘에 없는 단어는 칸이 없어요. TF의 분모는 질문의 전체 단어 수 그대로예요.
- 질문의 IDF는 말뭉치에서 구한 값을 그대로 써요.
- TF-IDF는 희소 벡터이고 단어 빈도 기반이에요. Word2Vec은 밀집 벡터이고 신경망을 학습해요.

| 실패 | 뜻 | 평가 지표 |
|---|---|---|
| 검색 실패 | 맞는 조각을 못 찾았어요 | Recall@k |
| 생성 실패 | 조각은 맞는데 LLM이 잘못 읽었어요 | Faithfulness |

### 실습 코드

```python
vectorizer = TfidfVectorizer(stop_words="english")
document_vectors = vectorizer.fit_transform(
    [chunk["text"] for chunk in chunks]
)                                             # (chunk 수, 어휘의 단어 수)
query_vector = vectorizer.transform([question])
scores = cosine_similarity(query_vector, document_vectors)[0]
top_indices = scores.argsort()[::-1][:k]
for i in top_indices:
    if scores[i] > 0:
        results.append({**chunks[i], "score": float(scores[i])})
context = "\n\n".join(f'[{r["source"]}]\n{r["text"]}' for r in results)
```

- 문서에는 `fit_transform`, 질문에는 `transform`이에요.
- `fit`은 어휘와 IDF를 배우고, `transform`은 벡터로 바꿔요.
- `scores`의 길이는 chunk 수예요.
- `argsort`는 argument sort예요. 낮은 점수부터 위치 번호를 돌려줘요.
- `[::-1]`은 뒤집기, `[:k]`는 앞의 k개예요. 점수가 0인 조각은 버려요.
- 문단은 `re.split(r"\n\s*\n", text)`로 나눠요. `re`는 regular expression이에요.

---

## 내가 틀렸던 곳

| 주제 | 올바른 규칙 |
|---|---|
| softmax 가중치 | 자기 exp ÷ 전체 exp의 합이에요. 가린 칸은 exp가 0이에요 |
| 위치 번호 함수 | `torch.arange`예요. `range` 앞에 a를 붙인 여섯 글자이고 r이 하나예요 |
| 점수 행렬 | XQ에 XK의 전치를 곱해요. XQ에 Q를 또 곱하지 않아요 |
| Linear 파라미터 | 입력 × 출력 + 출력이에요. bias를 빼먹지 않아요 |
| LayerNorm 분산 | 제곱 합 ÷ 칸의 수예요. 그다음 제곱근으로 나눠요 |
| BERT의 유형 | 인코더 전용이에요. BART가 인코더-디코더예요 |
| 미세 조정 메모리 | 가중치 2 + 기울기 2 + 옵티마이저 8 = 파라미터 하나에 12바이트예요 |
| 메모리 문제의 숫자 | 문제의 파라미터 수부터 확인하고, 세 가지를 모두 더해요 |
| LoRA 파라미터 수 | 랭크 × 입력 크기 + 출력 크기 × 랭크예요 |
| TF-IDF | TF × IDF예요. 로그 안은 전체 문서 수 ÷ 단어가 든 문서 수예요 |
| `argsort` | 0부터 세는 위치 번호를 돌려줘요. `[:k]`면 답도 k개예요 |
| 크기 쓰기 | (행의 수, 열의 수)로 써요. 곱해서 한 숫자로 쓰지 않아요 |
