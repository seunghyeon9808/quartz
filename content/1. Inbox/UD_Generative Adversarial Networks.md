---
dg-publish: "true"
---

## 🗺️ Chapter 15 한눈에 보기 (Mindmap)

```mermaid
flowchart LR
    Root(["<b>Ch 15. 생성적 적대 신경망</b><br/>(Generative Adversarial Networks, GANs)"])

    Root --> Mech["<b>1. 기본 메커니즘과 한계</b>"]
    Mech --> M1["<b>생성자(G) vs 판별자(D)</b><br/>미니맥스 게임(내시 균형)으로 진짜 같은 샘플 합성"]
    Mech --> M2["<b>DCGAN 아키텍처</b><br/>100D 잠재 변수 → 분수 스트라이드 합성곱 업샘플링"]
    Mech --> M3["<b>주요 실패 모드</b><br/>모드 누락(Mode dropping)과 모드 붕괴(Mode collapse)"]

    Root --> Stab["<b>2. 이론적 분석과 안정성 개선</b>"]
    Stab --> S1["<b>JS 발산과 기울기 소실</b><br/>최적 판별자에서 JS 발산 최소화 → 두 분포 분리 시 기울기 0"]
    Stab --> S2["<b>바서슈타인 거리 (Earth Mover's)</b><br/>확률 질량 이동 작업량 → 두 분포가 떨어져 있어도 매끄러운 기울기"]
    Stab --> S3["<b>WGAN & WGAN-GP</b><br/>쌍대 문제(Dual) 활용, 판별자 립시츠 상수(<1) 제약"]

    Root --> Qual["<b>3. 고품질 생성 기법 & StyleGAN</b>"]
    Qual --> Q1["<b>3대 품질/다양성 트릭</b><br/>점진적 성장(Progressive), 미니배치 판별, 절단 트릭(Truncation)"]
    Qual --> Q2["<b>StyleGAN 아키텍처</b><br/>스케일별 노이즈 주입 + 매핑 네트워크(w)와 AdaIN으로 스타일 분리"]

    Root --> Cond["<b>4. 조건부 생성과 이미지 변환</b>"]
    Cond --> C1["<b>조건부 GAN 계열</b><br/>cGAN(속성 c 입력), ACGAN(클래스 분류), InfoGAN(속성 자동 분리)"]
    Cond --> C2["<b>이미지 변환 (Image Translation)</b><br/>Pix2Pix(쌍 데이터+PatchGAN), SRGAN(적대적 손실), CycleGAN(비쌍 순환 일관성)"]
```

---

## 0. 생성적 적대 신경망(GAN)의 핵심 개념
- **비확률적 생성 모델:** GAN은 데이터에 대한 명시적인 확률 분포 $\Pr(\mathbf{x})$를 구축하지 않고(따라서 새로운 데이터 포인트의 우도 평가 불가), 오직 **학습 데이터셋과 구별할 수 없는(indistinguishable) 새로운 샘플을 합성하는 메커니즘** 만을 학습함.
- **두 네트워크의 경쟁:**
  1. **생성자 (Generator, $\mathbf{x}^* = \mathbf{g}[\mathbf{z}, \boldsymbol{\theta}]$):** 단순한 기저 분포(예: 표준 정규분포 또는 균등분포)에서 뽑은 무작위 노이즈(잠재 변수 $\mathbf{z}$)를 데이터 공간(이미지 등)으로 매핑하여 합성 샘플 $\mathbf{x}^*$를 만듦.
  2. **판별자 (Discriminator, $f[\mathbf{x}, \boldsymbol{\phi}]$):** 입력받은 샘플이 **실제 학습 데이터($y=1$)인지 생성자가 만든 가짜 샘플($y=0$)인지 구별(이진 분류)** 함.
- 판별자가 구별에 성공하면 그 차이가 피드백 학습 신호가 되어 생성자를 개선하며, 최종적으로 판별자가 진짜와 가짜를 전혀 구별하지 못하는 상태(찍기 수준인 확률 $0.5$)에 도달하면 판별자는 버리고 생성자만 사용하여 사실적인 샘플을 생성함 (Figure 15.1).

---

## 15.1 학습 신호로서의 판별 (Discrimination as a Signal)

### ① GAN의 손실 함수와 미니맥스 게임 (Minimax Game, Figure 15.2)
1. **판별자($\boldsymbol{\phi}$)의 목표:** 실제 데이터 $\{\mathbf{x}_i\}$에는 레이블 $y=1$(높은 $\text{sig}[f[\mathbf{x}_i, \boldsymbol{\phi}]]$), 생성된 샘플 $\{\mathbf{x}_j^* = \mathbf{g}[\mathbf{z}_j, \boldsymbol{\theta}]\}$에는 레이블 $y=0$(낮은 $\text{sig}[f[\mathbf{x}_j^*, \boldsymbol{\phi}]]$)을 부여하도록 **이진 교차 엔트로피 손실(BCE)을 최소화** 함:
   $$\hat{\boldsymbol{\phi}} = \underset{\boldsymbol{\phi}}{\text{argmin}} \left[ \sum_{j} -\log\Big[ 1 - \text{sig}\big[f[\mathbf{x}_j^*, \boldsymbol{\phi}]\big] \Big] - \sum_{i} \log\Big[ \text{sig}\big[f[\mathbf{x}_i, \boldsymbol{\phi}]\big] \Big] \right]$$
2. **생성자($\boldsymbol{\theta}$)의 목표:** 자신이 만든 샘플 $\mathbf{x}_j^* = \mathbf{g}[\mathbf{z}_j, \boldsymbol{\theta}]$가 판별자에 의해 진짜로 잘못 분류되도록(즉, 가짜일 확률 $1 - \text{sig}[f[\mathbf{g}[\mathbf{z}_j, \boldsymbol{\theta}], \boldsymbol{\phi}]]$가 작아져 위 손실 함수가 커지도록) **동일한 목적 함수를 최대화** 함:
   $$\hat{\boldsymbol{\theta}} = \underset{\boldsymbol{\theta}}{\text{argmax}} \left[ \min_{\boldsymbol{\phi}} \left[ \sum_{j} -\log\Big[ 1 - \text{sig}\big[f[\mathbf{g}[\mathbf{z}_j, \boldsymbol{\theta}], \boldsymbol{\phi}]\big] \Big] - \sum_{i} \log\Big[ \text{sig}\big[f[\mathbf{x}_i, \boldsymbol{\phi}]\big] \Big] \right] \right]$$
   - 이를 **미니맥스 게임(Minimax game)** 이라 하며, 이론적 해는 한 함수에 대해서는 최솟값이고 다른 함수에 대해서는 최댓값인 **내시 균형(Nash equilibrium)** 임.
3. **실제 교대 학습용 두 손실 함수 ($L[\boldsymbol{\phi}]$와 $L[\boldsymbol{\theta}]$):**
   최대화 문제를 최소화 문제로 바꾸고($-1$ 곱함) $\boldsymbol{\theta}$와 무관한 두 번째 항을 제거하면, 매 스텝마다 잠재 변수 배치 $\{\mathbf{z}_j\}$와 실제 데이터 배치 $\{\mathbf{x}_i\}$를 뽑아 다음 두 손실 함수를 교대로 경사 하강법 업데이트함:
   $$L[\boldsymbol{\phi}] = \sum_{j} -\log\Big[ 1 - \text{sig}\big[f[\mathbf{g}[\mathbf{z}_j, \boldsymbol{\theta}], \boldsymbol{\phi}]\big] \Big] - \sum_{i} \log\Big[ \text{sig}\big[f[\mathbf{x}_i, \boldsymbol{\phi}]\big] \Big] \quad (\text{판별자 최소화})$$
   $$L[\boldsymbol{\theta}] = \sum_{j} \log\Big[ 1 - \text{sig}\big[f[\mathbf{g}[\mathbf{z}_j, \boldsymbol{\theta}], \boldsymbol{\phi}]\big] \Big] \quad (\text{생성자 최소화})$$

### ② DCGAN (Deep Convolutional GAN, Figure 15.3 ~ 15.4)
이미지 생성을 위해 고안된 초기 합성곱 기반 GAN 아키텍처:
- **생성자:** 균등분포에서 뽑은 100차원 잠재 벡터 $\mathbf{z}$를 선형 변환으로 $4 \times 4 \times 1024$ 텐서로 바꾼 뒤, 4개의 **분수 스트라이드 합성곱(Fractionally-strided convolution — Stride $0.5$ 전치 합성곱)** 층을 거쳐 해상도를 2배씩 키우고 채널 수를 줄여 최종 $\arctan$ 함수를 통해 $[-1, 1]$ 범위의 $64 \times 64 \times 3$ 이미지를 출력함.
- **판별자:** 일반 CNN 분류기 구조로 $64 \times 64 \times 3$ 이미지를 점진적으로 다운샘플링하여 $1 \times 1 \times 1$ 스칼라로 만든 뒤 시그모이드를 통과시킴.
- **까다로운 학습 조건과 실패 모드 (Figure 15.5):**
  - DCGAN이 수렴하려면 풀링 대신 스트라이드 합성곱 사용, 특정 층을 제외한 BatchNorm 적용, 판별자에 Leaky ReLU 사용, 모멘텀 계수를 낮춘 Adam 사용 등 매우 엄격한 휴리스틱 조합이 필수적이었음.
  - **모드 누락 (Mode Dropping):** 생성자가 사실적인 이미지를 만들긴 하지만 전체 데이터 분포 중 일부 하위 집단(예: 수염 있는 얼굴)을 아예 생성하지 못하는 현상.
  - **모드 붕괴 (Mode Collapse):** 극단적인 경우로, 생성자가 입력 잠재 변수 $\mathbf{z}$를 거의 무시하고 **단 하나 또는 소수의 똑같은 이미지로만 모든 출력을 붕괴** 시켜 버리는 현상.

---

## 15.2 학습 안정성 개선: JS 발산 분석과 바서슈타인 GAN (Improving Stability)

### ① 원래 GAN 손실 함수의 수학적 의미: 젠센-섀넌 발산 (Jensen-Shannon Divergence)
생성된 샘플의 분포를 $\Pr(\mathbf{x}^*)$, 실제 데이터 분포를 $\Pr(\mathbf{x})$라 할 때 판별자 손실을 기댓값(적분)으로 쓰고, 주어진 생성자에 대한 **최적의 판별자** $\Pr(\mathbf{x}\text{ is real}) = \text{sig}[f[\mathbf{x}, \boldsymbol{\phi}]] = \frac{\Pr(\mathbf{x})}{\Pr(\mathbf{x}^*) + \Pr(\mathbf{x})}$를 대입하여 정리하면 상수항을 제외하고 두 분포 사이의 **젠센-섀넌 발산($D_{JS}$)** 이 도출됨 (Problem 15.1~15.2):
$$D_{JS}\Big[ \Pr(\mathbf{x}^*) \;\Big\Vert\; \Pr(\mathbf{x}) \Big] = \frac{1}{2} D_{KL}\left[ \Pr(\mathbf{x}^*) \;\middle\Vert\; \frac{\Pr(\mathbf{x}^*) + \Pr(\mathbf{x})}{2} \right] + \frac{1}{2} D_{KL}\left[ \Pr(\mathbf{x}) \;\middle\Vert\; \frac{\Pr(\mathbf{x}^*) + \Pr(\mathbf{x})}{2} \right]$$
$$= \underbrace{\frac{1}{2} \int \Pr(\mathbf{x}^*) \log\left[ \frac{2\Pr(\mathbf{x}^*)}{\Pr(\mathbf{x}^*) + \Pr(\mathbf{x})} \right] d\mathbf{x}^*}_{\text{품질 강제 (Quality: 가짜만 있는 영역 페널티)}} + \underbrace{\frac{1}{2} \int \Pr(\mathbf{x}) \log\left[ \frac{2\Pr(\mathbf{x})}{\Pr(\mathbf{x}^*) + \Pr(\mathbf{x})} \right] d\mathbf{x}}_{\text{커버리지 강제 (Coverage: 진짜만 있는 영역 페널티)}}$$
- **모드 누락(Mode dropping)이 발생하는 잠재적 이유:** 원래 판별자/생성자 손실 식(15.6)을 보면 두 번째 적분 항($\mathbb{E}_{\mathbf{x}}[\log\text{sig}[f[\mathbf{x}, \boldsymbol{\phi}]]]$)은 생성자($\mathbf{x}^*$)에 의존하지 않아 생성자 업데이트 시 무시됨 $\rightarrow$ 그 결과 생성자는 전체 커버리지에는 신경 쓰지 않고 높은 품질의 일부 샘플만 안전하게 생성하려는 경향을 보임.

### ② 판별자가 너무 똑똑해질 때 발생하는 기울기 소실 (Vanishing Gradients, Figure 15.6 ~ 15.7)
- 고차원 공간에서 생성 샘플들의 저차원 부분공간(매니폴드)과 실제 데이터들의 저차원 부분공간은 **서로 겹치지 않고 완전히 분리(disjoint)** 되어 있을 가능성이 매우 높음.
- **치명적 결함:** 두 확률 분포가 겹치지 않고 떨어져 있으면 **JS 발산(및 KL 발산)은 거리가 얼마나 떨어져 있든 상관없이 상수(또는 무한대)가 되어 기울기(gradient)가 완전히 $0$이 됨**!
- 기하학적으로도 판별자가 진짜와 가짜를 완벽히 분리해 버리면, 생성된 샘플들이 위치한 영역에서 판별자 시그모이드 곡선이 완전히 평평해져(기울기 $\approx 0$) 생성자를 어느 방향으로 움직여야 할지 알려주는 그래디언트가 소실됨 (판별자를 너무 잘 학습시킬수록 생성자의 그래디언트가 지수적으로 소멸함 — Figure 15.7).

### ③ 바서슈타인 거리 (Wasserstein / Earth Mover's Distance)와 WGAN (Figure 15.8)
두 분포가 겹치지 않고 멀리 떨어져 있을 때도 두 분포 사이의 거리에 비례하여 매끄럽게 감소하는 기울기를 제공하는 거리 척도:
- **직관 (흙 옮기기 거리, Earth Mover's Distance):** 한 확률 분포의 질량(흙더미)을 다른 확률 분포 모양으로 옮기는 데 필요한 **최소 작업량(Work = 이동한 질량 $\times$ 이동 거리)** .
- **원 문제 (Primal Form) — 최적 수송 계획 (Optimal Transport Plan, $\mathbf{P}$ 또는 $\pi$):**
  - 이산 분포: $D_w[\Pr(x) \parallel q(x)] = \min_{\mathbf{P}} \left[ \sum_{i,j} P_{ij} \cdot |i - j| \right]$ (단, $\sum_j P_{ij} = \Pr(x=i)$, $\sum_i P_{ij} = q(x=j)$, $P_{ij} \ge 0$).
  - 연속 분포: $D_w[\Pr(\mathbf{x}), q(\mathbf{x})] = \min_{\pi[\bullet,\bullet]} \left[ \iint \pi(\mathbf{x}_1, \mathbf{x}_2) \cdot \Vert \mathbf{x}_1 - \mathbf{x}_2 \Vert d\mathbf{x}_1 d\mathbf{x}_2 \right]$.
- **쌍대 문제 (Dual Form — Kantorovich-Rubinstein Duality)와 WGAN 손실 함수:**
  선형 계획법의 쌍대성(Duality) 정리를 이용하면, 수송 행렬 $\mathbf{P}$를 직접 구하는 대신 **기울기의 절댓값(립시츠 상수, Lipschitz constant)이 $1$ 이하인 함수 $f[\mathbf{x}]$** 에 대한 최대화 문제로 변환할 수 있음:
  $$D_w\big[\Pr(\mathbf{x}), q(\mathbf{x})\big] = \max_{f[\mathbf{x}]} \left[ \int \Pr(\mathbf{x})f[\mathbf{x}]d\mathbf{x} - \int q(\mathbf{x})f[\mathbf{x}]d\mathbf{x} \right] \quad \left(\text{단, } \left\Vert \frac{\partial f[\mathbf{x}]}{\partial \mathbf{x}} \right\Vert < 1\right)$$
  - 이를 신경망 판별자(비평가, Critic — 마지막 시그모이드 없음!) $f[\mathbf{x}, \boldsymbol{\phi}]$와 생성자 $\mathbf{g}[\mathbf{z}_j, \boldsymbol{\theta}]$의 샘플 평균으로 근사한 것이 **바서슈타인 GAN (WGAN) 손실 함수** 임:
    $$L[\boldsymbol{\phi}] = \sum_{j} f\big[\mathbf{g}[\mathbf{z}_j, \boldsymbol{\theta}], \boldsymbol{\phi}\big] - \sum_{i} f[\mathbf{x}_i, \boldsymbol{\phi}] \quad \left(\text{제약 조건: 모든 }\mathbf{x}\text{에서 }\left\Vert \frac{\partial f[\mathbf{x}, \boldsymbol{\phi}]}{\partial \mathbf{x}} \right\Vert < 1\right)$$
  - **립시츠 제약($<1$) 구현 방법:** ① 판별자 가중치를 작은 구간(예: $[-0.01, 0.01]$)으로 강제 클리핑(**Weight clipping**), ② 그래디언트 노름이 $1$에서 벗어날수록 페널티를 부여하는 정규화 항 추가(** WGAN-GP, Gradient Penalty**), 또는 ③ 스펙트럼 정규화(** Spectral Normalization**).

---

## 15.3 고품질 이미지 생성을 위한 3가지 핵심 기법 (Progressive Growing, Minibatch Discrimination, Truncation)

1. **점진적 성장 (Progressive Growing, Figure 15.9, 15.11):**
   - 처음부터 고해상도 이미지를 생성하는 대신, 먼저 **$4 \times 4$ 초저해상도 이미지** 를 생성하고 판별하는 작은 GAN을 학습시킴.
   - 학습이 수렴하면 생성자와 판별자 양쪽에 새 층을 추가해 **$8 \times 8 \rightarrow 16 \times 16 \rightarrow \dots \rightarrow 1024 \times 1024$** 로 해상도를 단계적으로 2배씩 키워가며 학습함 (새 층을 추가할 때는 잔차 연결을 이용해 기존 저해상도 업샘플링 이미지 위에 새 층의 출력을 서서히 페이드인 fade-in 시킴).
2. **미니배치 판별 (Mini-batch Discrimination):**
   - 모드 붕괴(Mode collapse)를 막기 위해, 판별자 후반부 층에서 개별 이미지뿐만 아니라 **미니배치 전체에 걸친 특징 통계량(예: 각 공간 위치·특징별 배치 내 표준편차의 평균)** 을 계산해 특징 맵으로 추가함.
   - 만약 생성자가 똑같은 이미지만 반복 생성하면 배치 내 분산이 $0$이 되어 실제 데이터 배치의 분산과 즉시 구별되므로, 판별자가 생성자에게 **배치 내 다양성(variation)을 유지하도록 강제하는 신호** 를 보낼 수 있음!
3. **절단 트릭 (Truncation Trick, Figure 15.10):**
   - 추론(샘플링) 시 잠재 변수 $\mathbf{z}$를 표준 정규분포에서 뽑을 때, 평균($\mathbf{0}$)에서 $\tau$ 표준편차 이상 멀리 떨어진 낮은 확률의 샘플들을 버리고 다시 뽑거나 잘라냄.
   - 임계값 $\tau$를 작게 줄일수록($\tau = 2.0 \rightarrow 1.0 \rightarrow 0.5 \rightarrow 0.04$) **생성 이미지들의 다양성(diversity)은 줄어들지만, 평균적인 시각적 품질(quality)과 사실성은 크게 향상됨** (품질-다양성 트레이드오프 조절).

---

## 15.4 조건부 생성 (Conditional Generation, Figure 15.13 ~ 15.15)
무작위 이미지가 아니라 원하는 속성(예: 특정 숫자 클래스, 머리 색깔, 나이 등)을 가진 샘플을 제어하여 생성하기 위한 3가지 아키텍처:

1. **조건부 GAN (Conditional GAN, cGAN — Figure 15.13a):**
   - 속성 벡터 $\mathbf{c}$를 **생성자 $\mathbf{g}[\mathbf{z}, \mathbf{c}, \boldsymbol{\theta}]$와 판별자 $f[\mathbf{x}, \mathbf{c}, \boldsymbol{\phi}]$ 양쪽 모두에 추가 입력** 으로 넣어줌.
   - 판별자는 입력 이미지가 사실적인지뿐만 아니라 **주어진 속성 $\mathbf{c}$와 일치하는지** 까지 함께 판별함.
2. **보조 분류기 GAN (Auxiliary Classifier GAN, ACGAN — Figure 15.13b, 15.14):**
   - $C$개의 이산 클래스를 조건으로 줄 때, 속성 $\mathbf{c}$를 생성자에만 입력하고 판별자에는 입력하지 않음.
   - 대신 판별자가 **$C + 1$개의 출력** 을 내놓도록 설계하여, **첫 번째 출력(시그모이드)은 진짜/가짜 여부를 판별하고 나머지 $C$개 출력(소프트맥스)은 입력 이미지가 어느 클래스에 속하는지 직접 분류** 하게 함.
3. **InfoGAN (Figure 15.13c, 15.15):**
   - 레이블된 속성 데이터 없이 **데이터의 중요한 의미론적 속성들을 비지도 방식으로 자동 발견(분리된 잠재 공간, Disentangled latent space 구축)** 하는 모델.
   - 생성자 입력을 순수 노이즈 $\mathbf{z}$와 미지정 랜덤 속성 변수 $\mathbf{c}$(이산형 및 연속형)로 나누어 넣은 뒤, 판별자가 진짜/가짜 판별과 동시에 **생성자에 들어갔던 속성 변수 $\mathbf{c}$를 역으로 재구성(예측)** 하도록 학습시킴.
   - 판별자가 $\mathbf{c}$를 쉽게 복원하려면 생성자가 $\mathbf{c}$를 이미지의 가장 눈에 띄고 해석하기 쉬운 특징에 매핑해야 하므로, 학습 후 이산 변수 $c_1$은 자동으로 숫자 종류($0 \sim 9$)를, 연속 변수 $c_2, c_3$는 글자의 기울기(회전)와 획의 굵기를 각각 독립적으로 제어하게 됨 (Figure 15.15)!

---

## 15.5 적대적 손실을 활용한 이미지 변환 (Image Translation, Figure 15.16 ~ 15.18)
잠재 노이즈 $\mathbf{z}$ 없이 하나의 이미지를 다른 스타일의 이미지로 변환(흑백$\to$컬러, 스케치$\to$실사, 저해상도$\to$고해상도, 말$\to$얼룩말)할 때, 판별자를 **"출력 이미지가 사실적으로 보이게 강제하는 사전 확률(Prior)"** 로 활용하는 3가지 방식:

### ① Pix2Pix (쌍으로 된 Before/After 학습 데이터 사용, Figure 15.16)
- **구조:** 입력 이미지 $\mathbf{c}$(예: 흑백 이미지, 스케치)를 **U-Net** 생성자 $\mathbf{x}^* = \mathbf{g}[\mathbf{c}, \boldsymbol{\theta}]$에 통과시켜 타깃 이미지(컬러, 실사)로 변환함.
- **2가지 결합 손실 함수:**
  1. **콘텐츠 손실 (Content Loss):** 정답 이미지 $\mathbf{x}$와 생성 이미지 사이의 **$\ell_1$ 노름($\Vert \mathbf{x} - \mathbf{g}[\mathbf{c}, \boldsymbol{\theta}] \Vert_1$)** 에 페널티를 주어 이미지의 전반적인 큰 구조가 일치하게 함.
  2. **적대적 손실 — PatchGAN 판별자:** 판별자 $f[\mathbf{c}, \mathbf{x}, \boldsymbol{\phi}]$가 변환 전/후 이미지 쌍 $(\mathbf{c}, \mathbf{x})$를 입력받아 진짜 쌍인지 가짜 쌍인지 구별함. 큰 구조는 콘텐츠 손실이 잡아주므로, 판별자는 국소적인 질감(local texture)의 사실성만 평가하도록 이미지의 각 국소 수용 영역(패치)마다 진짜/가짜를 판별해 평균 내는 완전 합성곱 **PatchGAN** 을 사용함.

### ② 적대적 손실 (Adversarial Loss)과 SRGAN (초해상화, Figure 15.17)
- 판별자에 변환 전 입력 이미지 $\mathbf{c}$를 함께 넣지 않고, 일반 지도 학습 네트워크의 **출력물이 타깃 도메인의 실제 이미지들과 구별되는지 여부만 판별** 하는 방식 (짝지어진 데이터가 없어도 타깃 도메인의 추가 실제 이미지들을 판별자 학습에 활용 가능).
- **SRGAN (Super-Resolution GAN):** 저해상도 이미지를 4배 고해상도로 업샘플링할 때 **① 픽셀 제곱 오차(Content loss) + ② VGG 네트워크 은닉층 활성화 제곱 오차(Perceptual / VGG loss — 의미론적 유사성) + ③ 고해상도 판별자의 적대적 손실(Adversarial loss)** 의 3가지를 결합하여, 단순 보간법의 흐릿함을 없애고 선명하고 사실적인 고주파 디테일을 생성함.

### ③ CycleGAN (짝지어진 쌍이 없는 Unpaired 데이터 간의 양방향 변환, Figure 15.18)
- 일반 사진과 모네(Monet)의 그림, 또는 말(Horse) 사진과 얼룩말(Zebra) 사진처럼 **두 도메인 각각의 이미지 집합은 많지만 1:1로 짝지어진(paired) 정답 이미지가 전혀 없을 때** 사용하는 모델.
- **핵심 아이디어:** 첫 번째 도메인에서 두 번째 도메인으로 변환하는 모델 $\mathbf{c}' = \mathbf{g}[\mathbf{c}, \boldsymbol{\theta}]$와, 다시 원래 도메인으로 되돌리는 역방향 모델 $\mathbf{c} = \mathbf{g}'[\mathbf{c}', \boldsymbol{\theta}']$ 두 개를 동시에 학습시킴.
- **3가지 손실의 결합:**
  1. **순환 일관성 손실 (Cycle-Consistency Loss):** 이미지를 상대 도메인으로 변환했다가 다시 원래 도메인으로 역변환했을 때 **원본 이미지가 그대로 복원($\mathbf{g}'[\mathbf{g}[\mathbf{c}]] \approx \mathbf{c}$)** 되도록 강제함.
  2. **적대적 손실 (Adversarial Loss):** 변환된 이미지가 각 타깃 도메인의 실제 이미지들과 구별되지 않게 함.
  3. **콘텐츠 손실 ($\ell_1$ Content Loss):** 변환 전후의 전체적인 레이아웃과 포즈가 유지되게 함.

---

## 15.6 StyleGAN: 스케일별 스타일과 확률적 노이즈의 완벽한 분리 (Figure 15.19 ~ 15.20)
기존 GAN들과 달리 잠재 변수를 네트워크의 여러 지점에 전략적으로 주입하여 **인간에게 의미 있는 핵심 속성(스타일)을 해상도 스케일별로 제어** 하고, **무작위적인 세부 변동(노이즈)과 분리** 한 현대적 GAN 아키텍처:

1. **주 생성 파이프라인 (learned constant 시작):**
   - 노이즈 벡터로 시작하는 대신, **학습된 고정 상수 텐서($4 \times 4 \times 512$)** 에서 출발하여 합성곱과 업샘플링을 거쳐 최종 해상도까지 키워 나감.
2. **스케일별 확률적 노이즈 주입 (Stochastic Noise Injection):**
   - 매 합성곱 층 직후마다 현재 공간 해상도와 같은 크기의 독립적인 가우시안 노이즈 $\mathbf{z}_1, \mathbf{z}_2, \dots$에 채널별 학습 스케일 $\boldsymbol{\psi}_1, \boldsymbol{\psi}_2, \dots$를 곱해 더해줌.
   - 이는 머리카락의 정확한 가닥 위치, 주근깨, 피부 모공처럼 **전체적인 인상(정체성)은 바꾸지 않는 미세하고 확률적인 디테일** 을 각 스케일에서 담당함.
3. **매핑 네트워크($\mathbf{w}$)와 적응형 인스턴스 정규화 (AdaIN)를 통한 스타일 제어:**
   - 스타일 잠재 변수 $\mathbf{z} \in \mathbb{R}^{512}$를 곧바로 쓰지 않고, 먼저 **7층 완전 연결 네트워크(Mapping network)** 에 통과시켜 중간 잠재 변수 **$\mathbf{w}$** 로 변환함 ($\rightarrow$ 입력 분포의 제약을 벗어나 머리 모양, 얼굴 각도 같은 **실세계의 독립적인 속성들이 서로 얽히지 않고 분리(decorrelate / disentangle)** 되도록 함).
   - 이 $\mathbf{w}$를 선형 변환한 벡터 $\mathbf{y}_1, \mathbf{y}_2, \dots$를 주 파이프라인의 각 해상도 단계마다 주입하여 노이즈가 더해진 특징 맵의 **채널별 평균과 분산을 새롭게 설정** 함 (**적응형 인스턴스 정규화, Adaptive Instance Normalization / AdaIN**).
   - **스케일별 제어 효과 (Figure 15.20):**
     - *초기 저해상도 층($4\times 4 \sim 8\times 8$)의 $\mathbf{w}$ 변경:* 얼굴 전체 형태, 머리 포즈(각도), 안경 유무 등 **거시적(Coarse) 스타일** 변화.
     - *중간 해상도 층($16\times 16 \sim 32\times 32$)의 $\mathbf{w}$ 변경:* 이목구비의 세부 모양과 표정 등 **중간(Medium) 스타일** 변화.
     - *후반 고해상도 층의 $\mathbf{w}$ 변경:* 머리카락 색상, 피부 톤, 조명 등 **미세(Fine) 색상 스타일** 변화.

---

## 15.7 참고 노트 (Notes) 및 연습문제 핵심 포인트

### ① GAN 역전 (Inverting GANs)과 실제 이미지 편집
- GAN은 잠재 변수에서 이미지로의 순방향 매핑($\mathbf{z} \rightarrow \mathbf{x}^*$)만 학습하고 역방향 매핑($\mathbf{x} \rightarrow \mathbf{z}$)은 없기 때문에, **실제 사진(Real image)** 을 StyleGAN의 잠재 공간으로 가져와 편집(Resynthesis)하려면 해당 이미지를 가장 잘 재구성하는 잠재 변수를 찾는 **GAN 역전(GAN Inversion)** 이 필요함.
- **2가지 역전 방법:** ① 이미지를 잠재 변수로 매핑하는 별도의 **인코더(Encoder) 네트워크** 를 학습시키거나, ② 임의의 $\mathbf{z}$(또는 확장된 스타일 공간 $\mathcal{W}+$)에서 출발해 생성된 이미지가 실제 사진과 같아지도록 **경사 하강법으로 $\mathbf{z}$를 직접 최적화** 함 (최근에는 역전 후 생성자 가중치까지 해당 이미지 주변에서 살짝 미세 조정하는 **Pivotal Tuning** 으로 완벽한 복원과 자연스러운 편집을 동시에 달성함).

### ② 주요 연습문제 (Problems) 포인트
- **Problem 15.1 & 15.2 (최적 판별자에서의 GAN 손실과 JS 발산의 정확한 관계):**
  - 생성 분포와 실제 분포가 완전히 같아지면($\Pr(\mathbf{x}^*) = \Pr(\mathbf{x})$), 최적 판별자의 출력은 모든 곳에서 $\frac{1}{2}$이 되므로 식 (15.8)의 손실은 **$\int \Pr(\mathbf{x}^*)\log[\frac{1}{2}]d\mathbf{x}^* + \int \Pr(\mathbf{x})\log[\frac{1}{2}]d\mathbf{x} = -2\log[2] \approx -1.386$** 이 됨.
  - 일반 관계식: 식 (15.9)의 $D_{JS}$ 적분 내부 로그 분자에 있는 $2$를 밖으로 빼내면:
    $$D_{JS}\big[\Pr(\mathbf{x}^*) \parallel \Pr(\mathbf{x})\big] = \frac{1}{2} L[\boldsymbol{\phi}_{\text{opt}}] + \log[2] \quad \Longleftrightarrow \quad L[\boldsymbol{\phi}_{\text{opt}}] = 2 D_{JS}\big[\Pr(\mathbf{x}^*) \parallel \Pr(\mathbf{x})\big] - 2\log[2]$$
- **Problem 15.4 & 15.5 (겹치지 않는 두 분포에서 KL/JS 발산 vs 바서슈타인 거리 비교):**
  - 구간 $[0, 1]$ 위의 균등분포와 구간 $[a, a+1]$ 위의 균등분포가 서로 겹치지 않을 때($|a| > 1$):
    - **KL 발산:** $\infty$ (정의 불가)
    - **JS 발산:** 거리 $a$가 $2$이든 $100$이든 상관없이 항상 상수 **$\log[2]$** 로 고정됨 ($\implies$ **미분값/기울기가 정확히 $0$** 이어서 경사 하강법 작동 불가!).
    - **바서슈타인 거리:** 이동 거리 $|a|$에 비례하여 매끄럽게 증가하므로 어느 위치에서나 명확한 내리막 그래디언트를 제공함!
- **Problem 15.6 (100차원 잠재 공간에서의 절단 트릭과 버려지는 확률 질량):**
  - 1차원 표준 정규분포에서 $[-\tau, \tau]$ 안에 들어올 확률을 $p_1 = \text{erf}[\tau/\sqrt{2}]$라 하면, 독립적인 **100차원** 잠재 벡터 $\mathbf{z}$의 모든 100개 성분이 동시에 $[-\tau, \tau]$ 안에 들어올 확률은 **$p_1^{100}$** 이 됨!
  - 예를 들어 $\tau = 2.0$일 때 1차원에서는 $95.45\%$가 유지되지만, 100차원에서는 $0.9545^{100} \approx 0.0095$가 되어 **원래 분포의 약 $99.05\%$가 버려지며**, $\tau = 1.0$($p_1 \approx 0.6827$)일 때는 $1 - 0.6827^{100} \approx \mathbf{99.9999999999999998\%}$가 버려짐 (Chapter 8에서 배운 고차원 공간의 구 껍질 집중 현상과 직결됨!).
