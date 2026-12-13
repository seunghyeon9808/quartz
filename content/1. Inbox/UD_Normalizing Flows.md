---
dg-publish: "true"
---

## 🗺️ Chapter 16 한눈에 보기 (Mindmap)

```mermaid
flowchart LR
    Root(["<b>Ch 16. 노멀라이징 플로우</b><br/>(Normalizing Flows)"])

    Root --> Math["<b>1. 변수 변환과 원리</b>"]
    Math --> M1["<b>밀도 변환과 야코비안 행렬식</b><br/>Pr(x|ϕ) = |∂f[z,ϕ]/∂z|⁻¹ · Pr(z)"]
    Math --> M2["<b>순방향(생성) vs 역방향(정규화)</b><br/>샘플링 x=f[z] / 우도 계산 z=f⁻¹[x]"]
    Math --> M3["<b>네트워크 층의 4대 필수 조건</b><br/>표현력, 가역성(전단사), 빠른 역함수, 빠른 야코비안 행렬식"]

    Root --> Layers["<b>2. 가역 네트워크 층 (Flows)</b>"]
    Layers --> L1["<b>기초 블록: 선형 & 원소별 플로우</b><br/>LU 분해(O(D²)) 선형 층 + 단조 증가 조각별 선형/스플라인"]
    Layers --> L2["<b>결합 플로우 (Coupling Flows)</b><br/>절반(h₁)은 유지, 나머지 절반(h₂)만 h₁의 함수로 가역 변환"]
    Layers --> L3["<b>자기회귀 플로우 (MAF vs IAF)</b><br/>MAF(학습 빠름, 샘플링 느림) vs IAF(샘플링 빠름, 학습 느림)"]
    Layers --> L4["<b>잔차 플로우 (iRevNet & iResNet)</b><br/>블록 교차 덧셈/뺄셈(iRevNet) vs 수축 사상+허친슨 추정(iResNet)"]

    Root --> App["<b>3. 다중 스케일과 응용</b>"]
    App --> A1["<b>다중 스케일 플로우 (Multi-Scale)</b><br/>잠재 변수 z를 분할하여 층마다 단계적 도입/제거"]
    App --> A2["<b>밀도 추정 & GLOW 이미지 합성</b><br/>유일한 정확 우도 계산, 역양자화(Dequantization), 1×1 합성곱+결합 층"]
    App --> A3["<b>다른 분포 근사 (Teacher-Student)</b><br/>역방향 KL 발산으로 느린 모델(MAF)을 빠른 모델(IAF)로 증류"]
```

---

## 0. 왜 노멀라이징 플로우(Normalizing Flows)인가?
- **GAN의 한계 극복:** Chapter 15의 GAN은 사실적인 샘플을 생성하지만 데이터에 대한 확률 분포 $\Pr(\mathbf{x})$를 정의하지 않아 새로운 샘플의 확률(우도)을 평가할 수 없음.
- **노멀라이징 플로우의 강점과 제약:**
  - 단순하고 다루기 쉬운 기저 분포(Base distribution, 보통 표준 정규분포 $\Pr(\mathbf{z})$)를 심층 신경망 $\mathbf{x} = \mathbf{f}[\mathbf{z}, \boldsymbol{\phi}]$에 통과시켜 복잡한 데이터 분포 $\Pr(\mathbf{x})$로 변환하는 **확률적 생성 모델** 임.
  - 4대 생성 모델 중 **유일하게 새로운 샘플 생성과 정확한(exact) 우도 평가를 모두 효율적으로 수행** 할 수 있음 (부가적으로 역전파 시 순전파 활성화 값을 저장할 필요가 없어 학습 메모리 요구량이 $O(K)$에서 **$O(1)$** 로 줄어듦).
  - 단, 이를 위해 신경망의 **모든 층이 역함수가 존재하는 가역 층(Invertible layer, 양방향 변환 가능)** 이어야 하고 잠재 변수 $\mathbf{z}$의 차원이 데이터 $\mathbf{x}$의 차원과 같아야 한다는 아키텍처 제약이 따름.

---

## 16.1 ~ 16.2 확률 분포의 변환 원리와 다변량 일반식

### ① 1차원 예제로 보는 확률 밀도의 변환 (Figure 16.1 ~ 16.3)
- 기저 분포 $\Pr(z)$를 따르는 확률 변수 $z$에 단조(일대일) 함수 $x = f[z, \boldsymbol{\phi}]$를 적용할 때:
  - 전체 확률 밀도의 아래 면적(총합)은 항상 $1$로 보존되어야 함.
  - 따라서 함수 $f[z, \boldsymbol{\phi}]$의 기울기 절댓값 $\left|\frac{\partial f[z, \boldsymbol{\phi}]}{\partial z}\right| > 1$이어서 구간이 옆으로 **늘어나는(stretched)** 영역에서는 확률 밀도(높이)가 **낮아지고**, 기울기가 $1$보다 작아 구간이 **압축되는(compressed)** 영역에서는 확률 밀도가 **높아짐** (Figure 16.2).
- **1D 확률 변환 공식 (변수 변환 정리):**
  $$\Pr(x | \boldsymbol{\phi}) = \left| \frac{\partial f[z, \boldsymbol{\phi}]}{\partial z} \right|^{-1} \cdot \Pr(z), \quad \text{where } z = f^{-1}[x, \boldsymbol{\phi}]$$
- **두 방향의 명칭 (Figure 16.3):**
  1. **순방향 매핑 ($\mathbf{x} = \mathbf{f}[\mathbf{z}, \boldsymbol{\phi}]$) — 생성 방향 (Generative direction):** 기저 분포에서 $\mathbf{z}^*$를 뽑아 새 데이터 샘플 $\mathbf{x}^*$를 생성할 때 사용.
  2. **역방향 매핑 ($\mathbf{z} = \mathbf{f}^{-1}[\mathbf{x}, \boldsymbol{\phi}]$) — 정규화 방향 (Normalizing direction):** 복잡한 데이터 분포 $\mathbf{x}$를 역함수 층들에 차례로 통과시켜 단순한 표준 정규분포(Normal distribution) $\mathbf{z}$로 흘러가게(flow) 만들어 데이터의 우도(확률)를 측정하고 학습할 때 사용 ($\rightarrow$ **"Normalizing Flows"** 라는 이름의 유래, Figure 16.4).

### ② 다변량 심층 신경망으로의 일반화 (General Case)
$D$차원 잠재 변수 $\mathbf{z} \in \mathbb{R}^D$에 $K$개의 가역 층을 합성한 심층 신경망 $\mathbf{x} = \mathbf{f}[\mathbf{z}, \boldsymbol{\phi}] = \mathbf{f}_K\big[\mathbf{f}_{K-1}[\dots \mathbf{f}_1[\mathbf{z}, \boldsymbol{\phi}_1] \dots], \boldsymbol{\phi}_K\big]$를 적용할 때:
- **역변환:** 각 층의 역함수를 역순으로 합성함:
  $$\mathbf{z} = \mathbf{f}^{-1}[\mathbf{x}, \boldsymbol{\phi}] = \mathbf{f}_1^{-1}\Big[\mathbf{f}_2^{-1}\big[\dots \mathbf{f}_K^{-1}[\mathbf{x}, \boldsymbol{\phi}_K]\dots\big], \boldsymbol{\phi}_1\Big]$$
- **야코비안 행렬식 (Jacobian Determinant)과 부피 변화:**
  1차원에서 도함수의 절댓값이 구간의 길이(면적) 변화율을 측정했다면, 다차원에서는 $D \times D$ **야코비안 행렬(Jacobian matrix) $\frac{\partial \mathbf{f}[\mathbf{z}, \boldsymbol{\phi}]}{\partial \mathbf{z}}$의 행렬식의 절댓값(Absolute determinant)** 이 미소 공간의 **부피 변화율(change in volume)** 을 측정함:
  $$\Pr(\mathbf{x} | \boldsymbol{\phi}) = \left| \frac{\partial \mathbf{f}[\mathbf{z}, \boldsymbol{\phi}]}{\partial \mathbf{z}} \right|^{-1} \cdot \Pr(\mathbf{z}) = \left| \frac{\partial \mathbf{f}^{-1}[\mathbf{x}, \boldsymbol{\phi}]}{\partial \mathbf{x}} \right| \cdot \Pr(\mathbf{z})$$
- **연쇄 법칙에 의한 야코비안 행렬식의 분해:**
  합성 함수의 야코비안 행렬은 각 층의 야코비안 행렬들의 곱이고, 행렬의 곱의 행렬식은 개별 행렬식들의 곱과 같으므로($|\mathbf{A}\mathbf{B}| = |\mathbf{A}||\mathbf{B}|$):
  $$\left| \frac{\partial \mathbf{f}[\mathbf{z}, \boldsymbol{\phi}]}{\partial \mathbf{z}} \right| = \left| \frac{\partial \mathbf{f}_K[\mathbf{f}_{K-1}, \boldsymbol{\phi}_K]}{\partial \mathbf{f}_{K-1}} \right| \cdot \left| \frac{\partial \mathbf{f}_{K-1}[\mathbf{f}_{K-2}, \boldsymbol{\phi}_{K-1}]}{\partial \mathbf{f}_{K-2}} \right| \cdots \left| \frac{\partial \mathbf{f}_1[\mathbf{z}, \boldsymbol{\phi}_1]}{\partial \mathbf{z}} \right|$$
- **학습 목적 함수 (음의 로그 우도 최소화):**
  $I$개의 학습 데이터 $\{\mathbf{x}_i\}_{i=1}^I$에 대해 $\mathbf{z}_i = \mathbf{f}^{-1}[\mathbf{x}_i, \boldsymbol{\phi}]$라 할 때:
  $$\hat{\boldsymbol{\phi}} = \underset{\boldsymbol{\phi}}{\text{argmin}} \left[ \sum_{i=1}^{I} \left( \log\left[ \left| \frac{\partial \mathbf{f}[\mathbf{z}_i, \boldsymbol{\phi}]}{\partial \mathbf{z}_i} \right| \right] - \log\big[ \Pr(\mathbf{z}_i) \big] \right) \right]$$

### ③ 플로우 네트워크 층이 갖추어야 할 4대 필수 조건 (Desiderata)
1. **충분한 표현력 (Expressiveness):** 층들을 결합했을 때 표준 정규분포를 임의의 복잡한 확률 밀도로 매핑할 수 있어야 함.
2. **가역성 (Invertibility):** 각 층이 입력과 출력 사이의 유일한 일대일 대응(**전단사 함수, Bijection**)이어야 함.
3. **효율적인 역함수 계산:** 우도 평가(학습 시 매 스텝 반복)를 위해 역함수 $\mathbf{f}_k^{-1}$을 닫힌 형태(closed-form)나 빠른 알고리즘으로 계산할 수 있어야 함.
4. **효율적인 야코비안 행렬식 계산:** 일반적으로 $D \times D$ 행렬의 행렬식 계산은 $O(D^3)$이 걸리므로, 행렬식을 $O(D)$ 수준으로 빠르게 구할 수 있는 특수 구조(예: 대각 행렬, 삼각 행렬)여야 함.

---

## 16.3 가역 네트워크 층의 5가지 설계 방식 (Invertible Network Layers)

### ① 선형 플로우 (Linear Flows)와 LU 분해
- 형태: $\mathbf{f}[\mathbf{h}] = \boldsymbol{\beta} + \boldsymbol{\Omega}\mathbf{h}$ (가중치 행렬 $\boldsymbol{\Omega} \in \mathbb{R}^{D \times D}$가 가역 행렬일 때).
- 일반 행렬 $\boldsymbol{\Omega}$는 역행렬과 행렬식($|\boldsymbol{\Omega}|$) 계산에 모두 **$O(D^3)$** 이 소요되어 고차원에서 비실용적임.
- **특수 행렬 활용과 LU 매개변수화:**
  - *대각 행렬:* 역행렬과 행렬식이 $O(D)$이지만 변수(차원)들 간에 상호작용이 전혀 없음.
  - *삼각 행렬 (Triangular matrix):* 역대입법(back-substitution)으로 역변환이 $O(D^2)$이고, **행렬식은 단순히 대각 원소들의 곱($O(D)$)** 임.
  - **LU 분해 직접 매개변수화:** 고정된 순열 행렬 $\mathbf{P}$, 하삼각 행렬 $\mathbf{L}$(대각 원소는 $1$), 대각 원소가 $0$인 상삼각 행렬 $\mathbf{U}$, 그리고 대각 행렬 $\mathbf{D}$를 사용해 가중치 행렬을 다음과 같이 정의함:
    $$\boldsymbol{\Omega} = \mathbf{P}\mathbf{L}(\mathbf{U} + \mathbf{D})$$
    이렇게 하면 모든 차원을 섞으면서도 역변환은 $O(D^2)$, 로그 행렬식은 단순히 **$\mathbf{D}$의 대각 원소 절댓값들의 로그 합($O(D)$)** 으로 즉시 계산됨!
- **한계:** 정규분포에 선형 변환을 아무리 가해도 결과는 여전히 또 다른 정규분포($\mathcal{N}(\boldsymbol{\beta} + \boldsymbol{\Omega}\boldsymbol{\mu}, \boldsymbol{\Omega}\boldsymbol{\Sigma}\boldsymbol{\Omega}^T)$)일 뿐이므로(Problem 16.5~16.6), 선형 플로우만으로는 비가우시안 분포를 절대 표현할 수 없음.

### ② 원소별 플로우 (Elementwise Flows, Figure 16.5)
- 비선형성을 도입하기 위해 입력 벡터의 각 원소 $h_d$에 단조 증가하는 1D 비선형 가역 함수 $f[h_d, \boldsymbol{\phi}]$를 독립적으로 적용함:
  $$\mathbf{f}[\mathbf{h}] = \big[ f[h_1, \boldsymbol{\phi}], f[h_2, \boldsymbol{\phi}], \dots, f[h_D, \boldsymbol{\phi}] \big]^T$$
- 각 출력이 대응하는 입력 하나에만 의존하므로 **야코비안 행렬은 대각 행렬** 이 되며, 행렬식은 단순히 대각 미분값들의 곱($\prod_{d=1}^D \left|\frac{\partial f[h_d]}{\partial h_d}\right|$)이 됨.
- 고정된 Leaky ReLU(Problem 16.7)나, 양수 기울기 파라미터 $\phi_1, \dots, \phi_K$로 이루어진 **단조 증가 조각별 선형 함수(Piecewise linear function, Figure 16.5)** 또는 단조 스플라인(Monotonic splines)을 사용함.
- **한계:** 비선형이지만 차원들을 서로 섞지 못해 변수 간 상관관계를 만들지 못하므로, 주로 아래의 결합 플로우나 자기회귀 플로우의 내부 부품으로 쓰임.

### ③ 결합 플로우 (Coupling Flows — RealNVP, GLOW의 핵심, Figure 16.6)
빠른 순방향·역방향 계산과 빠른 야코비안 행렬식을 동시에 달성하는 가장 실용적인 구조:
- 입력 벡터를 두 부분 $\mathbf{h} = [\mathbf{h}_1^T, \mathbf{h}_2^T]^T$로 절반씩 나눔.
- **순방향 변환:** 첫 번째 절반 $\mathbf{h}_1$은 그대로 복사하고, 두 번째 절반 $\mathbf{h}_2$는 원소별 가역 변환 $\mathbf{g}[\bullet, \boldsymbol{\phi}]$에 통과시키되 **그 변환 파라미터 $\boldsymbol{\phi}[\mathbf{h}_1]$을 첫 번째 절반 $\mathbf{h}_1$의 비선형 함수(일반 신경망)** 로부터 계산함:
  $$\mathbf{h}'_1 = \mathbf{h}_1$$
  $$\mathbf{h}'_2 = \mathbf{g}\big[ \mathbf{h}_2, \boldsymbol{\phi}[\mathbf{h}_1] \big]$$
- **역방향 변환 (놀라운 핵심 트릭!):**
  $$\mathbf{h}_1 = \mathbf{h}'_1$$
  $$\mathbf{h}_2 = \mathbf{g}^{-1}\big[ \mathbf{h}'_2, \boldsymbol{\phi}[\mathbf{h}_1] \big]$$
  - $\mathbf{h}_1 = \mathbf{h}'_1$을 이미 그대로 알고 있으므로, 역방향에서도 똑같이 순방향 신경망 $\boldsymbol{\phi}[\mathbf{h}_1]$을 실행해 파라미터를 얻은 뒤 $\mathbf{g}^{-1}$만 취하면 됨! 따라서 **파라미터를 계산하는 복잡한 신경망 $\boldsymbol{\phi}[\mathbf{h}_1]$(예: 깊은 CNN, ResNet)은 전혀 가역 함수일 필요가 없음**!
- **야코비안 행렬식:** 야코비안이 블록 하삼각 행렬(좌상단은 항등 행렬 $\mathbf{I}$, 우하단은 대각 행렬 $\frac{\partial \mathbf{g}}{\partial \mathbf{h}_2}$)이 되므로 행렬식은 단순히 **$\mathbf{g}$의 대각 미분값들의 곱($O(D)$)** 이 됨.
- 모든 변수가 고르게 변환되도록 매 결합 층 사이마다 순열 행렬이나 **$1 \times 1$ 합성곱(LU 분해)** 으로 차원(채널) 순서를 섞어줌.

### ④ 자기회귀 플로우 (Autoregressive Flows: MAF vs IAF, Figure 16.7)
결합 플로우를 극단으로 일반화하여 각 차원 $d$를 하나의 블록으로 취급함. $d$번째 출력 $h'_d$가 이전 $1 \sim (d-1)$번째 입력들에 의존하는 조건자(conditioner) 신경망 $\boldsymbol{\phi}[\mathbf{h}_{1:d-1}]$에 의해 가역 변환기(transformer) $g[\bullet]$로 변환됨 (충분히 유연하면 모든 확률 분포를 근사할 수 있는 **보편 근사자 Universal approximator** 임):
$$h'_d = g\big[ h_d, \boldsymbol{\phi}[\mathbf{h}_{1:d-1}] \big]$$
- **순방향 vs 역방향의 비대칭적 속도:**
  - 입력 $\mathbf{h}$가 모두 주어졌을 때 출력 $\mathbf{h}'$의 모든 성분은 마스킹된 네트워크를 통해 **단 한 번에 병렬 계산 가능** 함.
  - 반면 $\mathbf{h}'$로부터 $\mathbf{h}$를 구하는 **역변환** 은 $h_1$을 먼저 구해야 $\boldsymbol{\phi}[h_1]$을 넣어 $h_2$를 구하고, 그다음 $h_3$을 구할 수 있으므로 **반드시 $1$번부터 $D$번까지 순차적으로(sequentially) 계산해야 해서 고차원에서 매우 느림**!
- **MAF vs IAF의 트레이드오프:**
  1. **마스크드 자기회귀 플로우 (Masked Autoregressive Flow, MAF):** 위 병렬 방향을 **정규화($\mathbf{x} \rightarrow \mathbf{z}$) 방향** 으로 정의한 모델 $\rightarrow$ **우도 평가와 학습은 병렬로 매우 빠르지만, 샘플 생성($\mathbf{z} \rightarrow \mathbf{x}$)이 순차적이어서 매우 느림**.
  2. **역 자기회귀 플로우 (Inverse Autoregressive Flow, IAF):** 병렬 방향을 **생성($\mathbf{z} \rightarrow \mathbf{x}$) 방향** 으로 정의한 모델 $\rightarrow$ **새로운 샘플 생성은 병렬로 매우 빠르지만, 학습 데이터의 우도 평가가 느림** (보통 빠른 학습을 위해 MAF를 교사 Teacher 모델로 먼저 학습시킨 뒤 빠른 샘플링이 가능한 IAF 학생 Student 모델로 지식 증류함 — 섹션 16.5.3).

### ⑤ 잔차 플로우 (Residual Flows: iRevNet & iResNet, Figure 16.8 ~ 16.9)
1. **iRevNet (Figure 16.8):** 입력을 $\mathbf{h}_1, \mathbf{h}_2$로 나누어 두 번의 교차 잔차 덧셈을 수행함:
   $$\text{순방향: } \mathbf{h}'_1 = \mathbf{h}_1 + \mathbf{f}_1[\mathbf{h}_2, \boldsymbol{\phi}_1], \quad \mathbf{h}'_2 = \mathbf{h}_2 + \mathbf{f}_2[\mathbf{h}'_1, \boldsymbol{\phi}_2]$$
   $$\text{역방향: } \mathbf{h}_2 = \mathbf{h}'_2 - \mathbf{f}_2[\mathbf{h}'_1, \boldsymbol{\phi}_2], \quad \mathbf{h}_1 = \mathbf{h}'_1 - \mathbf{f}_1[\mathbf{h}_2, \boldsymbol{\phi}_1]$$
   - 임의의 비가역 신경망 $\mathbf{f}_1, \mathbf{f}_2$에 대해 덧셈을 뺄셈으로 바꾸기만 하면 즉시 역변환이 가능하여 초심층 네트워크 학습 시 메모리 절감용으로 쓰이지만, 일반적인 $\mathbf{f}_1, \mathbf{f}_2$에 대해 야코비안 행렬식을 빠르게 구할 방법이 없음.
2. **iResNet과 수축 사상 (Contraction Mappings, Figure 16.9):**
   - 일반 잔차 층 $\mathbf{h}' = \mathbf{h} + \mathbf{f}[\mathbf{h}, \boldsymbol{\phi}]$에서 잔차 함수 $\mathbf{f}[\bullet, \boldsymbol{\phi}]$의 **립시츠 상수가 $1$ 미만** (두 점 사이의 거리를 항상 $\beta < 1$배로 줄이는 **수축 사상, Contraction mapping** — 가중치 행렬의 최대 고윳값/스펙트럼 노름 $<1$)이 되도록 제약함.
   - **역변환 (바나흐 고정점 정리):** 임의의 초기값 $\mathbf{z}_0$에서 시작하여 $\mathbf{z}_{k+1} = \mathbf{h}' - \mathbf{f}[\mathbf{z}_k]$를 반복(fixed-point iteration)하면 고정점 $\mathbf{z} + \mathbf{f}[\mathbf{z}] = \mathbf{h}'$로 반드시 수렴하여 역함수를 수치적으로 구할 수 있음.
   - **로그 야코비안 행렬식 근사 (테일러 급수 + 허친슨 대각합 추정량):**
     행렬 항등식 $\log\big|\mathbf{I} + \frac{\partial \mathbf{f}}{\partial \mathbf{h}}\big| = \text{trace}\big[\log[\mathbf{I} + \frac{\partial \mathbf{f}}{\partial \mathbf{h}}]\big]$을 테일러 멱급수로 전개함:
     $$\log\left| \mathbf{I} + \frac{\partial \mathbf{f}[\mathbf{h}, \boldsymbol{\phi}]}{\partial \mathbf{h}} \right| = \sum_{k=1}^{\infty} \frac{(-1)^{k-1}}{k} \text{trace}\left[ \left(\frac{\partial \mathbf{f}[\mathbf{h}, \boldsymbol{\phi}]}{\partial \mathbf{h}}\right)^k \right]$$
     여기서 거대 행렬 $\mathbf{A}$의 대각합 $\text{trace}[\mathbf{A}]$는 평균 $\mathbf{0}$, 공분산 $\mathbf{I}$인 정규분포 노이즈 벡터 $\boldsymbol{\epsilon}$을 이용한 **허친슨 대각합 추정량(Hutchinson's trace estimator)**:
     $$\text{trace}[\mathbf{A}] = \mathbb{E}\big[\boldsymbol{\epsilon}^T \mathbf{A} \boldsymbol{\epsilon}\big] \approx \frac{1}{I}\sum_{i=1}^{I} \boldsymbol{\epsilon}_i^T \mathbf{A} \boldsymbol{\epsilon}_i$$
     로 빠르게 근사하여 우도를 평가함.

---

## 16.4 ~ 16.5 다중 스케일 플로우와 3대 응용 (Multi-Scale Flows & Applications)

### ① 다중 스케일 플로우 (Multi-Scale Flows, Figure 16.10)
- 가역성을 위해 잠재 공간 $\mathbf{z}$의 전체 차원은 데이터 $\mathbf{x}$와 같아야 하지만, 모든 차원을 네트워크 처음부터 끝까지 전부 통과시키는 것은 비효율적임.
- 따라서 잠재 벡터를 $\mathbf{z} = [\mathbf{z}_1, \mathbf{z}_2, \dots, \mathbf{z}_N]$으로 분할하여, 생성 방향에서는 작은 차원 $\mathbf{z}_1$만 먼저 처리하다가 층을 거치며 $\mathbf{z}_2, \mathbf{z}_3$를 단계적으로 합류시키고, 반대로 정규화($\mathbf{x} \rightarrow \mathbf{z}$) 방향에서는 몇 개 층을 거칠 때마다 일부 채널들을 떼어내어 곧바로 기저 정규분포로 보내어 우도를 평가함으로써 연산량과 메모리를 크게 줄임.

### ② 3대 핵심 응용 (Applications)
1. **정확한 확률 밀도 모델링 및 이상치 탐지 (Modeling Densities & Anomaly Detection, Figure 16.11):**
   - 4대 생성 모델 중 유일하게 새 샘플의 정확한 로그 우도를 계산할 수 있으므로 정상 데이터의 밀도를 학습한 뒤 낮은 확률의 샘플을 이상치로 탐지함 *(단, 고차원 정규분포에서는 원점 근처가 확률 밀도는 가장 높지만 실제 전형적 집합 Typical set은 구 껍질에 존재하므로 단순 밀도 임계값만 쓰면 위험함 — Ch 8 참고)*.
2. **GLOW를 이용한 고해상도 이미지 합성 및 보간 (Synthesis & Interpolation, Figure 16.12 ~ 16.13):**
   - **GLOW (Kingma & Dhariwal, 2018):** ① 채널을 절반씩 나누는 **아핀 결합 층(Affine coupling layers)** + ② 채널을 섞는 **LU 분해 $1 \times 1$ 합성곱** + ③ $2 \times 2$ 공간 패치를 채널을 4배 늘려 압축하는 **다중 스케일 플로우** 구조를 결합한 대표 이미지 플로우 모델.
   - **역양자화 (Dequantization):** 디지털 이미지의 RGB 픽셀값은 이산적인 정수($0 \sim 255$)이므로 연속 밀도 모델이 이산 점 위치에 무한대의 확률 밀도 스파이크를 세우는 것을 막기 위해 학습 전 입력 픽셀에 미세한 연속 노이즈를 더해줌.
   - **온도 조절 샘플링 & 완벽한 잠재 공간 보간:** 기저 분포를 양의 거듭제곱($\Pr(\mathbf{z})^T$)으로 뾰족하게 만들어 평균 근처에서 샘플링함으로써(GAN의 절단 트릭과 유사) 사실적인 이미지를 생성하며, 정확한 역함수 $\mathbf{f}^{-1}$이 존재하므로 **실제 사람 사진 두 장을 잠재 공간으로 정확히 투영해 선형 보간한 뒤 다시 이미지로 완벽히 되돌릴 수 있음** (Figure 16.13).
3. **다른 확률 밀도 모델의 근사 및 증류 (Approximating Other Density Models, Figure 16.14):**
   - 확률 밀도 $q(\mathbf{x})$를 평가하기는 쉽지만 샘플링이 느린 **교사 모델(Teacher, 예: MAF)** 이 있을 때, 샘플링이 빠른 **학생 플로우 모델(Student, $\Pr(\mathbf{x}|\boldsymbol{\phi})$, 예: IAF)** 로 이를 근사할 수 있음.
   - 실제 데이터 없이 학생 모델에서 직접 샘플 $\mathbf{x}_i = \mathbf{f}[\mathbf{z}_i, \boldsymbol{\phi}]$를 생성한 뒤(직접 생성했으므로 역함수를 계산할 필요 없이 $\mathbf{z}_i$를 이미 알고 있음!), 학생 분포와 교사 분포 사이의 **역방향 KL 발산(Reverse KL divergence)** 을 최소화하여 학습함 (Problem 16.11 — Parallel WaveNet 음성 합성이나 VAE의 복잡한 사후 분포 근사에 활용됨).

---

## 16.6 참고 노트 (Notes) 및 연습문제 핵심 포인트
- **연속 시간 플로우 — Neural ODE (Chen et al., 2018):** 잔차 연결을 상미분방정식(ODE)의 이산화로 보고 은닉 상태의 변화를 직접 미분방정식 $\frac{\partial \mathbf{h}(t)}{\partial t} = \mathbf{f}[\mathbf{h}(t), t, \boldsymbol{\phi}]$로 모델링하는 무한소(infinitesimal) 플로우. 역방향으로 적분하면 자동으로 역변환이 되며, 야코비안 행렬식 대신 도함수의 대각합($\text{trace}$)을 시간에 대해 적분하여 로그 우도 변화를 계산함.
- **Problem 16.3 (역변환의 야코비안 행렬식):** 역함수의 미분 법칙에 의해 역변환 $\mathbf{z} = \mathbf{f}^{-1}[\mathbf{x}, \boldsymbol{\phi}]$의 야코비안 행렬식은 순방향 야코비안 행렬식의 **역수(reciprocal)** 이며, 각 층의 역변환 야코비안 행렬식들의 곱으로 분해됨:
  $$\left| \frac{\partial \mathbf{f}^{-1}[\mathbf{x}, \boldsymbol{\phi}]}{\partial \mathbf{x}} \right| = \left| \frac{\partial \mathbf{f}[\mathbf{z}, \boldsymbol{\phi}]}{\partial \mathbf{z}} \right|^{-1} = \prod_{k=1}^{K} \left| \frac{\partial \mathbf{f}_k[\mathbf{f}_{k-1}, \boldsymbol{\phi}_k]}{\partial \mathbf{f}_{k-1}} \right|^{-1}$$
- **Problem 16.11 (역방향 KL 발산으로 타깃 분포 $q(\mathbf{x})$를 근사할 때의 두 가지 강력한 이점):**
  - 학생 모델 샘플 $\mathbf{x}_i = \mathbf{f}[\mathbf{z}_i, \boldsymbol{\phi}]$로 역방향 KL 발산 $D_{KL}\big[\Pr(\mathbf{x}|\boldsymbol{\phi}) \parallel q(\mathbf{x})\big] = \int \Pr(\mathbf{x}|\boldsymbol{\phi})\log\big[\frac{\Pr(\mathbf{x}|\boldsymbol{\phi})}{q(\mathbf{x})}\big]d\mathbf{x}$를 근사할 때:
    1. **정규화 상수($\kappa$) 몰라도 됨:** 타깃 분포를 비정규화 형태 $\tilde{q}(\mathbf{x}) = \kappa \cdot q(\mathbf{x})$로만 알고 있어도, 로그를 취하면 $\log[\kappa]$가 $\boldsymbol{\phi}$와 무관한 덧셈 상수로 분리되어 미분 시 사라지므로 정규화 상수를 계산할 필요가 없음!
    2. **역함수 계산이 필요 없음:** 학습 시 외부 데이터 $\mathbf{x}$를 $\mathbf{f}^{-1}$에 넣는 대신 항상 기저 분포에서 $\mathbf{z}_i$를 뽑아 순방향 $\mathbf{f}[\mathbf{z}_i, \boldsymbol{\phi}]$로만 평가하므로, 역함수 계산이 느리거나 닫힌 형태가 없는 플로우(예: IAF, 평면/방사 플로우)도 빠르게 학습시킬 수 있음!
