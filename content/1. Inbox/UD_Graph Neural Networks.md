---
dg-publish: "true"
---

## 🗺️ Chapter 13 한눈에 보기 (Mindmap)

```mermaid
flowchart LR
    Root(["<b>Ch 13. 그래프 신경망</b><br/>(Graph Neural Networks, GNN)"])

    Root --> Rep["<b>1. 그래프 표현과 성질</b>"]
    Rep --> R1["<b>3대 행렬 인코딩</b><br/>인접 행렬(A), 노드 임베딩(X), 에지 임베딩(E)"]
    Rep --> R2["<b>인접 행렬 거듭제곱 (Aᴸ)</b><br/>길이 L인 보행(walk)의 수 / 대각 원소는 연결 차수"]
    Rep --> R3["<b>순열 불변·등변성</b><br/>노드 인덱스 치환(X'=XP, A'=PᵀAP)에 무관해야 함"]

    Root --> Task["<b>2. 3대 태스크와 학습 패러다임</b>"]
    Task --> T1["<b>그래프·노드·에지 태스크</b><br/>그래프 분류(불변), 노드 분류(등변), 에지 예측(내적)"]
    Task --> T2["<b>귀납적 vs 직관적(Transductive)</b><br/>다수 그래프 규칙 학습 vs 단일 거대 그래프 내 미관측 노드 추론"]
    Task --> T3["<b>거대 그래프 배치 구성</b><br/>k-홉 수용 영역 확장 문제 → 이웃 샘플링 / 그래프 분할"]

    Root --> GCN["<b>3. 공간 기반 GCN과 변형</b>"]
    GCN --> G1["<b>기본 GCN 층</b><br/>Hₖ₊₁ = a[βₖ1ᵀ + ΩₖHₖ(A + I)] (이웃 집계 + 자기 자신)"]
    GCN --> G2["<b>집계(Aggregation) 변형</b><br/>평균(AD⁻¹), Kipf 정규화(D⁻¹/²AD⁻¹/²), 맥스 풀링"]
    GCN --> G3["<b>그래프 어텐션 (GAT)</b><br/>H'ₖ · Softmask[S, A + I] (데이터 기반 가중치 + 이웃 마스킹)"]
    GCN --> G4["<b>에지 그래프 (Edge Graph)</b><br/>원래 에지를 노드로 변환하여 에지 임베딩 업데이트"]
```

---

## 0. 왜 그래프 신경망(Graph Neural Networks)이 필요한가?
CNN(Chapter 10)은 이미지 같은 **규칙적인 격자(regular grid)** 데이터를 처리하고, 트랜스포머(Chapter 12)는 텍스트 같은 **가변 길이 시퀀스(sequences)** 를 처리한다면, **그래프 신경망(GNN)** 은 노드(Node)와 에지(Edge)로 이루어진 가장 일반적인 구조인 **그래프(Graph)** 를 처리함.

- **그래프 처리의 3가지 새로운 난제:**
  1. **가변적인 위상 구조 (Variable topology):** 그래프마다 노드와 에지의 수가 다르고, 각 노드마다 연결된 이웃의 개수가 제각각이며 위/아래/좌/우 같은 고정된 공간 방향이 없음.
  2. **초거대 규모 (Enormous scale):** 소셜 네트워크처럼 하나의 그래프에 수억~수십억 개의 노드가 존재할 수 있음.
  3. **단일 거대 그래프 학습 (Single monolithic graph):** 여러 학습 샘플로 학습하고 새 샘플로 테스트하는 기존 방식과 달리, 단 하나의 거대한 그래프 안에서 일부 노드만 레이블이 주어지고 나머지 노드를 예측해야 하는 경우(**Transductive setting**)가 흔함.

---

## 13.1 ~ 13.2 그래프의 종류와 수학적 표현 (What is a Graph & Graph Representation)

### ① 실세계의 그래프와 그래프의 유형 (Figure 13.1 ~ 13.2)
- **자연적인 그래프:** 도로망(위치-도로), 분자 구조(원자-화학 결합), 전자 회로(소자-전선), 소셜 네트워크(사람-친구 관계), 논문 인용망(논문-인용), 위키피디아(문서-하이퍼링크), 3D 포인트 클라우드($K$ 최근접 이웃 연결), 단백질 상호작용 등.
  - *(특수 케이스:* 순서 없는 **집합(Set)** 은 모든 노드가 서로 연결된 완전 그래프로, **이미지(Image)** 는 각 픽셀이 인접 픽셀과 연결된 규칙적 격자 그래프로 볼 수 있음).*
- **그래프의 분류 (Figure 13.2):**
  - **무방향 그래프 (Undirected graph):** 에지에 방향이 없고 대칭적인 그래프 (예: 페이스북 친구 관계). *이 챕터의 주요 초점.*
  - **방향 그래프 (Directed graph):** 에지가 한쪽 방향만 가리키는 비대칭 그래프 (예: 논문 인용 네트워크).
  - **지식 그래프 (Knowledge graph — 방향성 이종 다중 그래프):** 노드가 서로 다른 종류의 개체(사람, 국가, 회사 등)를 나타내고(**이종, Heterogeneous**), 두 노드 사이에 여러 종류의 관계 에지가 존재할 수 있는 그래프(** 다중 그래프, Multigraph**).
  - **기하학적 그래프 (Geometric graph) & 계층적 그래프 (Hierarchical graph):** 각 노드가 3D 공간 좌표를 갖는 그래프(포인트 클라우드) 및 작은 그래프들이 상위 그래프의 노드가 되는 구조.

### ② 그래프를 인코딩하는 3개의 행렬: $\mathbf{A}, \mathbf{X}, \mathbf{E}$ (Figure 13.3)
$N$개의 노드와 $E$개의 에지로 구성된 그래프는 다음 세 행렬로 완벽히 표현됨:
1. **인접 행렬 (Adjacency Matrix, $\mathbf{A} \in \{0, 1\}^{N \times N}$):** 노드 $m$과 노드 $n$ 사이에 에지가 있으면 $(m, n)$ 원소를 $1$, 없으면 $0$으로 둔 이진 행렬 (무방향 그래프에서는 항상 대칭 행렬 $\mathbf{A} = \mathbf{A}^T$이며, 거대 희소 그래프는 메모리 절약을 위해 연결 리스트로 저장함).
2. **노드 데이터 행렬 (Node Data Matrix, $\mathbf{X} \in \mathbb{R}^{D \times N}$):** 각 노드 $n$에 부여된 길이 $D$의 특징 벡터(**노드 임베딩, $\mathbf{x}_n$**)들을 열(column)로 모아 놓은 행렬.
3. **에지 데이터 행렬 (Edge Data Matrix, $\mathbf{E} \in \mathbb{R}^{D_E \times E}$):** 각 에지 $e$에 부여된 길이 $D_E$의 특징 벡터(**에지 임베딩, $\mathbf{e}_e$**)들을 열로 모아 놓은 행렬.

### ③ 인접 행렬의 선형대수적 성질: 보행(Walks)의 수 (Figure 13.4)
- 노드 $n$만 $1$이고 나머지는 $0$인 원-핫 열벡터에 인접 행렬 $\mathbf{A}$를 왼쪽에서 곱하면($\mathbf{A}\mathbf{e}_n$), 노드 $n$에서 **한 번의 이동(길이 1인 보행, walk of length 1)으로 도달할 수 있는 이웃 노드들** 의 위치가 추출됨.
- 여기에 다시 $\mathbf{A}$를 곱하면($\mathbf{A}^2 \mathbf{e}_n$), 노드 $n$에서 출발해 **길이 2인 보행(2번 이동)으로 각 노드에 도달하는 경로의 개수** 가 계산됨.
- **일반 성질:** 인접 행렬의 $L$제곱인 **$\mathbf{A}^L$의 $(m, n)$ 원소는 노드 $n$에서 노드 $m$까지 가는 길이 $L$인 고유한 보행(unique walks)의 개수** 를 나타냄 (같은 노드를 중복 방문하는 왕복 경로도 포함하므로 단순 경로 path와는 다름. 특히 $\mathbf{A}^2$의 대각 원소 $(n, n)$은 노드 $n$에서 이웃으로 갔다가 바로 돌아오는 경우의 수이므로 정확히 **노드 $n$에 연결된 에지의 개수, 즉 차수 Degree** 와 같음 — Problem 13.4).

### ④ 노드 인덱스의 순열(Permutation)과 변환 수식 (Figure 13.5)
- 이미지나 텍스트와 달리 그래프에서 **노드에 매긴 번호(인덱스 $1, 2, \dots, N$)는 완전히 임의적(arbitrary)** 이며, 번호 순서를 바꾼다고 해서 그래프 자체가 바뀌지 않음.
- 각 행과 열에 정확히 하나의 $1$만 있는 $N \times N$ **순열 행렬(Permutation matrix, $\mathbf{P}$)** 을 사용해 노드 인덱스 순서를 바꾸면, 노드 행렬 $\mathbf{X}$는 열이 치환되고 인접 행렬 $\mathbf{A}$는 행과 열이 모두 치환됨:
  $$\mathbf{X}' = \mathbf{X}\mathbf{P}, \quad \mathbf{A}' = \mathbf{P}^T \mathbf{A} \mathbf{P}$$
- 따라서 그래프를 처리하는 모든 신경망은 임의의 노드 번호 매김에 결과가 좌우되지 않도록 이 **순열 변환에 무관(등변 또는 불변)** 해야 함!

---

## 13.3 그래프 신경망의 3대 태스크와 손실 함수 (Tasks and Loss Functions, Figure 13.6)
GNN은 초기 노드 임베딩 $\mathbf{X}$와 인접 행렬 $\mathbf{A}$를 입력받아 $K$개의 층을 거치면서 각 노드가 그래프 내 주변 문맥(context) 정보를 통합한 최종 노드 임베딩 $\mathbf{H}_K \in \mathbb{R}^{D \times N}$을 출력함.

1. **그래프 수준 태스크 (Graph-level Tasks, Figure 13.6a):**
   - 그래프 전체에 하나의 레이블이나 수치 부여 (예: 분자의 녹는점 회귀 예측, 분자의 인체 독성 여부 이진 분류).
   - 마지막 층의 모든 노드 임베딩 $\mathbf{H}_K$를 **평균 풀링(Mean pooling: $\mathbf{H}_K \mathbf{1} / N$)** 등으로 합쳐 하나의 고정 크기 벡터로 만든 뒤 선형 변환과 활성화(시그모이드/소프트맥스)를 적용함:
     $$\Pr(y = 1 | \mathbf{X}, \mathbf{A}) = \text{sig}\big[ \beta_K + \boldsymbol{\omega}_K \mathbf{H}_K \mathbf{1} / N \big]$$
2. **노드 수준 태스크 (Node-level Tasks, Figure 13.6b):**
   - 그래프 내의 각 노드 $n$마다 개별적으로 분류 또는 회귀 예측 수행 (예: 3D 비행기 포인트 클라우드에서 각 점이 날개인지 동체인지 분류).
   - 각 노드의 최종 임베딩 열벡터 $\mathbf{h}_K^{(n)}$에 대해 독립적으로 예측 및 손실 계산:
     $$\Pr\big(y^{(n)} = 1 | \mathbf{X}, \mathbf{A}\big) = \text{sig}\Big[ \beta_K + \boldsymbol{\omega}_K \mathbf{h}_K^{(n)} \Big]$$
3. **에지 예측 태스크 (Edge Prediction / Link Prediction Tasks, Figure 13.6c):**
   - 두 노드 $m$과 $n$ 사이에 에지(연결)가 존재해야 하는지 여부를 이진 분류로 예측 (예: 소셜 네트워크 친구 추천).
   - 두 노드의 최종 임베딩 $\mathbf{h}_K^{(m)}$과 $\mathbf{h}_K^{(n)}$을 결합(예: **점곱 Dot product**)하여 스칼라로 만든 뒤 시그모이드 함수에 통과시킴:
     $$\Pr\big(y^{(mn)} = 1 | \mathbf{X}, \mathbf{A}\big) = \text{sig}\Big[ \mathbf{h}_K^{(m)T} \mathbf{h}_K^{(n)} \Big]$$

---

## 13.4 ~ 13.5 공간 기반 그래프 합성곱 네트워크 (Graph Convolutional Networks, GCN)

### ① GNN 층의 필수 설계 조건 2가지
1. **순열 등변성 및 불변성 (Permutation Equivariance & Invariance):**
   - GNN의 각 은닉층 함수 $\mathbf{F}[\bullet]$는 노드 순서를 $\mathbf{P}$로 바꾸면 출력 임베딩의 순서도 똑같이 바뀌는 **순열 등변성(Permutation equivariance)** 을 반드시 만족해야 함:
     $$\mathbf{H}_{k+1}\mathbf{P} = \mathbf{F}\big[\mathbf{H}_k \mathbf{P}, \mathbf{P}^T \mathbf{A} \mathbf{P}, \boldsymbol{\phi}_k\big]$$
   - 노드 분류와 에지 예측의 최종 출력 역시 순열 등변이어야 하며, 그래프 수준 분류의 최종 출력은 평균 풀링($\mathbf{H}_K \mathbf{P}\mathbf{1}/N = \mathbf{H}_K \mathbf{1}/N$)을 통해 노드 순서에 완전히 무관한 **순열 불변성(Permutation invariance)** 을 만족함 (Problem 13.6).
2. **노드 간 파라미터 공유와 이웃 집계 (Parameter Sharing & Aggregation):**
   - CNN이 모든 픽셀 위치에서 가중치를 공유하듯, GNN도 **모든 노드에서 동일한 가중치 파라미터를 공유** 함.
   - 그래프에서는 노드마다 이웃 수가 다르고 상대적 방향 순서가 없으므로, 이웃들의 순서에 영향을 받지 않는 대칭적 연산(예: **합산 Sum, 평균 Mean, 최댓값 Max**)으로 이웃 정보를 **집계(Aggregate)** 하여 관계적 귀납적 편향(Relational inductive bias)을 부여함.

### ② 기본 GCN 층의 수식과 행렬 표현 (Figure 13.7)
1. **개별 노드 $n$ 기준 수식:**
   - 먼저 노드 $n$의 이웃 집합 $\text{ne}[n]$에 속한 이웃 노드들의 임베딩을 모두 더함:
     $$\text{agg}[n, k] = \sum_{m \in \text{ne}[n]} \mathbf{h}_k^{(m)}$$
   - 현재 노드의 임베딩 $\mathbf{h}_k^{(n)}$과 집계된 이웃 임베딩 $\text{agg}[n, k]$에 동일한 선형 변환 $\boldsymbol{\Omega}_k$를 곱해 더하고 편향 $\boldsymbol{\beta}_k$와 활성화 함수 $\mathbf{a}[\bullet]$를 적용함:
     $$\mathbf{h}_{k+1}^{(n)} = \mathbf{a}\Big[ \boldsymbol{\beta}_k + \boldsymbol{\Omega}_k \cdot \mathbf{h}_k^{(n)} + \boldsymbol{\Omega}_k \cdot \text{agg}[n, k] \Big]$$
2. **전체 그래프 행렬 수식 (핵심 공식):**
   - 노드 임베딩 행렬 $\mathbf{H}_k$의 오른쪽에 인접 행렬 $\mathbf{A}$를 곱하면($\mathbf{H}_k \mathbf{A}$), 그 $n$번째 열이 정확히 이웃 임베딩들의 합 $\text{agg}[n, k]$가 됨!
   - 따라서 전체 노드의 업데이트를 단 한 줄의 행렬 연산으로 쓸 수 있음:
     $$\mathbf{H}_{k+1} = \mathbf{a}\big[ \boldsymbol{\beta}_k \mathbf{1}^T + \boldsymbol{\Omega}_k \mathbf{H}_k + \boldsymbol{\Omega}_k \mathbf{H}_k \mathbf{A} \big] = \mathbf{a}\Big[ \boldsymbol{\beta}_k \mathbf{1}^T + \boldsymbol{\Omega}_k \mathbf{H}_k (\mathbf{A} + \mathbf{I}) \Big]$$
   - 이 층은 순열 등변성($\mathbf{H}_{k+1}\mathbf{P} = \dots$)을 완벽히 만족함 (Problem 13.7).

### ③ 서로 다른 크기의 그래프들을 미니배치로 묶는 트릭 (Training with Batches)
- 그래프마다 노드 수 $N_i$가 달라서 $\mathbf{X}_i$와 $\mathbf{A}_i$의 크기가 제각각이므로 일반 3D 텐서로 쌓을 수 없음.
- **해결 트릭:** 배치 내의 여러 그래프들을 **서로 연결되지 않은 하나의 거대한 블록 대각 그래프(disjoint components of a single large graph)** 로 합쳐서($\mathbf{X}_{\text{batch}} = [\mathbf{X}_1, \mathbf{X}_2, \dots]$, $\mathbf{A}_{\text{batch}} = \text{diag}(\mathbf{A}_1, \mathbf{A}_2, \dots)$) 단일 GCN 수식으로 한 번에 병렬 실행한 뒤, 마지막 평균 풀링만 각 개별 그래프 범위 내에서 따로 수행함!

---

## 13.6 ~ 13.7 귀납적(Inductive) vs 직관적(Transductive) 학습과 거대 그래프 배치 샘플링

### ① 귀납적 설정 vs 직관적 설정 (Inductive vs. Transductive Models, Figure 13.8)
| 구분 | 귀납적 설정 (Inductive Setting) | 직관적 설정 (Transductive Setting / 반지도 학습) |
| :--- | :--- | :--- |
| **데이터 형태** | 레이블된 **다수의 학습 그래프들** 과 별도의 **새로운 테스트 그래프들** 이 분리되어 존재함 | **단 하나의 거대한 그래프** 안에서 일부 노드만 레이블이 있고 나머지 노드는 레이블이 없음 |
| **학습 목표** | 입력을 출력으로 매핑하는 **일반 규칙(함수)** 을 학습하여 처음 보는 새 그래프에 적용 | 규칙 일반화가 아니라 현재 그래프 내의 **레이블 없는 타깃 노드들의 레이블을 채워 넣는 것** |
| **특징 및 한계** | 그래프/노드/에지 태스크 모두 가능 | 레이블 없는 노드의 연결 패턴까지 활용 가능하나, 새 노드가 추가되면 재학습이 필요함 |

### ② 거대 단일 그래프(Transductive)에서의 수용 영역과 배치 샘플링 (Figure 13.9 ~ 13.11)
수백만 개의 노드를 가진 단일 그래프에서는 ① 순전파 시 모든 층의 전체 노드 임베딩을 메모리에 저장할 수 없고, ② 그래프가 1개뿐이어서 미니배치를 어떻게 나눌지 모호함.
- **$k$-홉 이웃 (수용 영역)과 그래프 확장 문제 (Graph Expansion Problem, Figure 13.9):**
  - 레이블된 노드 일부를 무작위로 뽑아 배치를 구성하면, $K$층 GNN에서 이 노드들을 계산하기 위해서는 이들과 연결된 **$K$-홉 이웃($K$-hop neighborhood — CNN의 수용 영역에 해당)** 서브그래프만 있으면 됨.
  - 그러나 층이 깊거나 연결이 조밀하면 몇 홉만 거슬러 올라가도 그래프 전체 노드가 수용 영역에 포함되어 버리는 **그래프 확장 문제** 가 발생함.
- **이를 해결하는 2대 샘플링/분할 기법:**
  1. **이웃 샘플링 (Neighborhood Sampling — GraphSAGE 등, Figure 13.10):** 출력층의 배치 노드에서 이전 층으로 거슬러 올라갈 때마다 모든 이웃을 다 가져오지 않고 **고정된 소수의 이웃(예: 3개)만 무작위로 샘플링** 하여 서브그래프 크기가 폭증하는 것을 제어함 (매 배치마다 새로 샘플링하므로 드롭아웃과 유사한 정규화 효과도 제공).
  2. **그래프 분할 (Graph Partitioning — Cluster-GCN 등, Figure 13.11):** 학습 전에 그래프 클러스터링 알고리즘을 사용해 절단되는 에지가 최소가 되도록 **거대 그래프를 여러 개의 작은 서로소 서브그래프들로 미리 분할** 함. 이후 각 서브그래프 하나(또는 여러 서브그래프의 조합 + 그 사이 에지 복원)를 하나의 미니배치로 삼아 학습함.

---

## 13.8 ~ 13.9 GCN 층의 다양한 변형과 에지 그래프 (Layers for GCNs & Edge Graphs)

### ① 현재 노드와 이웃 집계 정보의 결합 방식 변형
1. **대각 강화 (Diagonal Enhancement):** 현재 노드 자신에게 층별 학습 가능한 가중치 $(1 + \epsilon_k)$를 곱해 더 비중을 둠:
   $$\mathbf{H}_{k+1} = \mathbf{a}\Big[ \boldsymbol{\beta}_k \mathbf{1}^T + \boldsymbol{\Omega}_k \mathbf{H}_k \big(\mathbf{A} + (1 + \epsilon_k)\mathbf{I}\big) \Big]$$
2. **분리된 가중치 행렬 적용 (Separate Linear Transforms):** 이웃 집계 $\mathbf{H}_k \mathbf{A}$에는 $\boldsymbol{\Omega}_k$를, 현재 노드 $\mathbf{H}_k$에는 별도의 가중치 행렬 $\boldsymbol{\Psi}_k$를 적용함 (수직으로 쌓아 하나의 행렬 곱으로 표현 가능):
   $$\mathbf{H}_{k+1} = \mathbf{a}\big[ \boldsymbol{\beta}_k \mathbf{1}^T + \boldsymbol{\Omega}_k \mathbf{H}_k \mathbf{A} + \boldsymbol{\Psi}_k \mathbf{H}_k \big] = \mathbf{a}\left[ \boldsymbol{\beta}_k \mathbf{1}^T + \begin{bmatrix} \boldsymbol{\Omega}_k & \boldsymbol{\Psi}_k \end{bmatrix} \begin{bmatrix} \mathbf{H}_k \mathbf{A} \\ \mathbf{H}_k \end{bmatrix} \right]$$
3. **잔차 연결 (Residual Connections):** 변환 및 활성화된 이웃 집계 결과를 현재 노드 $\mathbf{H}_k$에 더하거나 수직으로 **연결(Concatenation)** 함.

### ② 이웃 집계(Aggregation) 연산의 변형: 평균, Kipf 정규화, 맥스 풀링
각 노드의 이웃 개수(차수)를 대각 원소로 가지는 $N \times N$ 대각 행렬을 **차수 행렬(Degree matrix, $\mathbf{D}$)** 이라 할 때:
1. **평균 집계 (Mean Aggregation):** 이웃 수 $|\text{ne}[n]|$에 따라 값의 크기가 달라지는 것을 막기 위해 합 대신 **이웃들의 평균** 을 사용함:
   $$\text{agg}[n] = \frac{1}{|\text{ne}[n]|}\sum_{m \in \text{ne}[n]} \mathbf{h}_m \quad \Longleftrightarrow \quad \mathbf{H}_{k+1} = \mathbf{a}\Big[ \boldsymbol{\beta}_k \mathbf{1}^T + \boldsymbol{\Omega}_k \mathbf{H}_k \big(\mathbf{A}\mathbf{D}^{-1} + \mathbf{I}\big) \Big]$$
2. **Kipf 정규화 (Kipf Normalization — Kipf & Welling, 2017):** 이웃이 아주 많은 허브 노드로부터 오는 정보는 고유성이 낮으므로 현재 노드 차수와 이웃 노드 차수의 기하평균 $\sqrt{|\text{ne}[n]||\text{ne}[m]|}$으로 나누어 가중치를 낮춤:
   $$\text{agg}[n] = \sum_{m \in \text{ne}[n]} \frac{\mathbf{h}_m}{\sqrt{|\text{ne}[n]||\text{ne}[m]|}} \quad \Longleftrightarrow \quad \mathbf{H}_{k+1} = \mathbf{a}\Big[ \boldsymbol{\beta}_k \mathbf{1}^T + \boldsymbol{\Omega}_k \mathbf{H}_k \big(\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2} + \mathbf{I}\big) \Big]$$
3. **맥스 풀링 집계 (Max Pooling Aggregation):** 이웃 벡터들의 원소별 최댓값 $\text{agg}[n] = \max_{m \in \text{ne}[n]}[\mathbf{h}_m]$을 취함.

### ③ 어텐션 기반 집계: 그래프 어텐션 네트워크 (Graph Attention Networks, GAT, Figure 13.12)
이웃 노드를 동등하게(또는 위상 차수로만) 가중합하는 대신, 트랜스포머처럼 **노드 데이터 자체에 의존하는 어텐션 가중치** 로 이웃을 집계함:
1. 먼저 선형 변환 $\mathbf{H}'_k = \boldsymbol{\beta}_k \mathbf{1}^T + \boldsymbol{\Omega}_k \mathbf{H}_k$를 계산함.
2. 두 노드 $m, n$의 변환된 벡터를 위아래로 이어 붙인 뒤 학습 파라미터 벡터 $\boldsymbol{\phi}_k$와 내적하고 활성화 함수를 적용해 유사도 행렬 $\mathbf{S}$의 원소 $s_{mn}$을 구함:
   $$s_{mn} = a\left[ \boldsymbol{\phi}_k^T \begin{bmatrix} \mathbf{h}'_m \\ \mathbf{h}'_n \end{bmatrix} \right]$$
3. **$\text{Softmask}[\mathbf{S}, \mathbf{A} + \mathbf{I}]$ 적용:** 유사도 행렬 $\mathbf{S}$에서 **자신과 이웃이 아닌 위치($\mathbf{A} + \mathbf{I}$가 $0$인 위치)를 모두 $-\infty$로 마스킹** 한 뒤 열별 소프트맥스를 취해 연결된 이웃들에게만 어텐션을 배분함:
   $$\mathbf{H}_{k+1} = \mathbf{a}\Big[ \mathbf{H}'_k \cdot \text{Softmask}\big[\mathbf{S}, \mathbf{A} + \mathbf{I}\big] \Big]$$
   - *(GCN vs 셀프 어텐션 vs GAT 비교 — Figure 13.12:* GCN은 인접 행렬 $\mathbf{A}$로만 가중합하고, 트랜스포머 셀프 어텐션은 데이터 유사도로 모든 노드를 가중합한다면, **GAT는 데이터 유사도로 어텐션을 구하되 인접 행렬 $\mathbf{A}+\mathbf{I}$로 이웃만 남기는 두 방식의 결합** 임!).

### ④ 에지 그래프 (Edge Graph / Line Graph / Adjoint Graph, Figure 13.13)
- 에지 임베딩 $\mathbf{E}$를 업데이트하고 싶을 때는 원래 그래프의 **각 에지를 새로운 노드로 바꾸고, 원래 그래프에서 같은 노드를 공유하던 두 에지 사이에 새로운 에지를 연결** 한 **에지 그래프(Edge graph)** 로 변환함.
- 변환된 에지 그래프 위에서 똑같은 GCN 층을 실행하면 에지 임베딩들을 업데이트할 수 있으며, 노드 그래프와 에지 그래프 사이를 오가며 [노드$\to$노드, 노드$\to$에지, 에지$\to$노드, 에지$\to$에지]의 4가지 업데이트를 교차 수행할 수 있음.

---

## 13.10 참고 노트 (Notes) 및 연습문제 핵심 포인트

### ① 스펙트럼 기반 GNN vs 공간 기반 GNN, 그리고 표현력 한계(GIN)
- **스펙트럼 방법 (Spectral Methods):** 그래프 라플라시안 행렬 $\mathbf{L} = \mathbf{D} - \mathbf{A}$의 고유분해(푸리에 기저)를 통해 주파수 도메인에서 합성곱을 정의함(ChebNet 등). 그러나 고유분해 비용이 너무 크고 **그래프 구조가 조금만 바뀌어도 기저가 달라져 모델을 재학습해야 하는 치명적 단점** 때문에 현재는 공간 기반(Spatial) 방법이 주류를 이룸.
- **GNN의 그래프 구조 판별력과 GIN (Graph Isomorphism Network — Xu et al., 2019):**
  - 표준 평균/맥스 집계 GCN이나 GraphSAGE는 서로 다른 위상 구조를 가진 두 그래프를 구별하지 못하고 같은 출력으로 매핑하는 경우가 있음.
  - 고전적인 그래프 동형 판별 알고리즘인 **Weisfeiler-Lehman (WL) 테스트** 만큼 강력한 최대 판별력을 갖추려면 **단사 함수(injective)인 합산(Sum) 집계와 대각 강화, 다층 퍼셉트론(MLP)** 을 결합한 **GIN 업데이트 식** 을 사용해야 함:
    $$\mathbf{h}_{k+1}^{(n)} = \text{mlp}\left[ (1 + \epsilon_k)\mathbf{h}_k^{(n)} + \sum_{m \in \text{ne}[n]} \mathbf{h}_k^{(m)} \right]$$

### ② 왜 GNN은 깊게 쌓으면 성능이 나빠지는가? (Over-smoothing & Squashing)
CNN이나 트랜스포머와 달리 많은 GNN(초기 GCN, GraphSAGE 등)은 불과 **2~5층** 내외에서 최고 성능을 내고 층을 더 깊게 쌓으면 오히려 성능이 급락하는데, 그 원인은 3가지로 분석됨:
1. **과평활화 (Over-smoothing — Li et al., 2018):** 층을 거칠수록 $K$-홉 이웃 전체의 정보가 반복해서 평균화되면서, 결국 그래프 내 **모든 노드의 임베딩이 똑같은 값(랜덤 워크의 정상 분포)으로 수렴하여 중요한 국소적 차이 정보가 완전히 씻겨 나감(washed out)**.
2. **과압축 병목 (Over-squashing — Alon & Yahav, 2021):** 층이 깊어질수록 수용 영역 내 노드 수가 지수적으로 폭발하는데, 이 방대한 정보를 고정된 크기의 작은 노드 벡터 하나에 억지로 우겨넣으면서(squashed) 정보 병목이 발생함.
3. **가사 상태 (Suspended Animation) 및 기울기 소실:** 일정 깊이 이상에서 그래디언트 전파가 멈추는 현상 (최근에는 점프 지식 연결 Jump Knowledge, 초기 입력 잔차 연결, 가역 네트워크 등을 통해 1,000층 이상의 GNN 학습도 연구됨).

### ③ GNN의 정규화(DropEdge)와 계층적 풀링(DiffPool)
- **DropEdge (Rong et al., 2020):** 매 학습 반복마다 인접 행렬 $\mathbf{A}$의 일부 원소를 무작위로 $0$으로 마스킹하여 **에지를 무작위로 끊어주는 기법** (드롭아웃 및 데이터 증강 역할을 동시에 수행하여 과평활화와 과대적합을 완화함).
- **DiffPool (Ying et al., 2018):** 그래프 분류에서 마지막 층까지 전체 노드 크기를 그대로 유지하는 대신, CNN의 다운샘플링처럼 층이 깊어질수록 노드들을 미분 가능한 방식으로 클러스터링하여 점진적으로 더 작은(거친) 그래프로 축소해 나가는 계층적 풀링 기법.

### ④ 주요 연습문제 (Problems) 포인트
- **Problem 13.6 & 13.7 (순열 불변성 및 등변성 대수적 증명 핵심 항등식):**
  - 순열 행렬 $\mathbf{P}$는 모든 열과 행에 $1$이 하나씩뿐인 직교 행렬이므로 다음 두 항등식이 항상 성립함:
    $$\mathbf{P}\mathbf{1} = \mathbf{1} \quad (\text{1벡터의 순서를 섞어도 그대로 1벡터}), \qquad \mathbf{P}\mathbf{P}^T = \mathbf{P}^T\mathbf{P} = \mathbf{I}$$
  - *그래프 분류 불변성:* $\mathbf{H}_K \mathbf{P}\mathbf{1}/N = \mathbf{H}_K(\mathbf{P}\mathbf{1})/N = \mathbf{H}_K \mathbf{1}/N$이므로 순열 $\mathbf{P}$가 완벽히 소거됨.
  - *GCN 층 등변성:* 입력에 $\mathbf{H}_k \mathbf{P}$와 $\mathbf{P}^T \mathbf{A}\mathbf{P}$를 대입하면 이웃 집계 항이 $(\mathbf{H}_k \mathbf{P})(\mathbf{P}^T \mathbf{A}\mathbf{P}) = \mathbf{H}_k(\mathbf{P}\mathbf{P}^T)\mathbf{A}\mathbf{P} = (\mathbf{H}_k \mathbf{A})\mathbf{P}$가 되고 편향 항도 $\boldsymbol{\beta}_k \mathbf{1}^T = \boldsymbol{\beta}_k (\mathbf{P}\mathbf{1})^T = \boldsymbol{\beta}_k \mathbf{1}^T \mathbf{P}$가 되어 전체 출력에서 $\mathbf{P}$가 오른쪽 밖으로 묶여 나와 등변성이 증명됨!
- **Problem 13.9 (GraphSAGE의 자기 자신 포함 평균 집계 행렬식):** 현재 노드 $\mathbf{h}_n$을 이웃들과 함께 묶어 $1 + |\text{ne}[n]|$로 나누는 평균 집계 $\text{agg}[n] = \frac{1}{1 + |\text{ne}[n]|}\big(\mathbf{h}_n + \sum_{m \in \text{ne}[n]} \mathbf{h}_m\big)$를 행렬로 표현하면 **$\mathbf{H}(\mathbf{A} + \mathbf{I})(\mathbf{D} + \mathbf{I})^{-1}$** 이 됨.
