---
dg-publish: "true"
---

## 🗺️ Chapter 17 한눈에 보기 (Mindmap)

```mermaid
flowchart LR
    Root(["<b>Ch 17. 변분 오토인코더</b><br/>(Variational Autoencoders, VAEs)"])

    Root --> LVM["<b>1. 비선형 잠재 변수 모델</b>"]
    LVM --> L1["<b>주변화 (Marginalization)</b><br/>Pr(x|ϕ) = ∫ Pr(x|z,ϕ)Pr(z)dz (무한 가우시안 혼합)"]
    LVM --> L2["<b>조상 샘플링 (Ancestral Sampling)</b><br/>z* ~ Norm[0,I] → x* ~ Norm[f[z*,ϕ], σ²I]"]
    LVM --> L3["<b>학습의 난제</b><br/>주변 우도 적분과 사후 분포 Pr(z|x,ϕ) 모두 계산 불가(Intractable)"]

    Root --> ELBO["<b>2. 증거 하한 (ELBO)</b>"]
    ELBO --> E1["<b>젠센 부등식 (Jensen's Inequality)</b><br/>오목 함수 log[E[y]] ≥ E[log[y]] 이용해 하한 유도"]
    ELBO --> E2["<b>부등식의 촘촘함 (Tightness)</b><br/>ELBO = log[Pr(x|ϕ)] - D_KL[q(z|θ) ‖ Pr(z|x,ϕ)]"]
    ELBO --> E3["<b>재구성 손실과 사전 분포 KL</b><br/>ELBO = ∫ q(z|x,θ)log[Pr(x|z,ϕ)]dz - D_KL[q(z|x,θ) ‖ Pr(z)]"]

    Root --> VAE["<b>3. 변분 근사와 VAE 아키텍처</b>"]
    VAE --> V1["<b>인코더(q)와 디코더(Pr)</b><br/>인코더 g[x,θ]가 변분 사후 정규분포의 평균(μ)·공분산(Σ) 예측"]
    VAE --> V2["<b>재매개변수화 트릭 (Reparameterization)</b><br/>z* = μ + Σ¹/²ϵ* (ϵ* ~ N(0,I))로 샘플링 연산 우회하여 역전파"]

    Root --> App["<b>4. 응용 및 심화</b>"]
    App --> A1["<b>중요도 샘플링 (Importance Sampling)</b><br/>인코더 q(z|x)를 제안 분포로 삼아 테스트 샘플 확률 근사"]
    App --> A2["<b>재합성(Resynthesis) & 구면 보간(Slerp)</b><br/>잠재 속성 벡터 연산 및 고차원 구 껍질 위 보간"]
    App --> A3["<b>잠재 공간 분리 (Disentanglement)</b><br/>β-VAE (β>1 가중치)와 Total Correlation VAE"]
```

---

## 0. 변분 오토인코더(VAE)에 대한 핵심 오해와 진실
- **확률적 생성 모델:** 노멀라이징 플로우(Chapter 16)와 마찬가지로 데이터에 대한 확률 분포 $\Pr(\mathbf{x})$를 학습하는 모델이지만, 플로우와 달리 신경망 층이 가역(invertible)일 필요도 없고 잠재 변수 $\mathbf{z}$의 차원이 데이터 $\mathbf{x}$보다 훨씬 작아도 됨. 단, 새로운 샘플 $\mathbf{x}^*$의 확률 $\Pr(\mathbf{x}^*)$를 **정확하게 계산할 수는 없음**.
- **핵심 개념 구분:** 흔히 "VAE가 곧 $\Pr(\mathbf{x})$의 확률 모델이다"라고 말하지만 이는 부정확함! 우리가 학습시키고자 하는 최종 확률 모델 자체는 **'비선형 잠재 변수 모델(Nonlinear latent variable model)'** 이며(여기에는 '변분'도 '오토인코더'도 없음), **VAE는 이 비선형 잠재 변수 모델의 학습을 돕기 위해 설계된 신경망 보조 아키텍처** 임.

---

## 17.1 ~ 17.2 잠재 변수 모델과 비선형 잠재 변수 모델 (Latent Variable Models)

### ① 잠재 변수 모델의 기본 원리: 주변화 (Marginalization, Figure 17.1)
다차원 데이터 $\mathbf{x}$의 복잡한 분포 $\Pr(\mathbf{x})$를 직접 수식으로 쓰는 대신, 관측 데이터 $\mathbf{x}$와 보이지 않는 은닉/잠재 변수 $\mathbf{z}$의 결합 분포 $\Pr(\mathbf{x}, \mathbf{z})$를 정의한 뒤 $\mathbf{z}$에 대해 적분(**주변화, Marginalization**)하여 $\Pr(\mathbf{x})$를 표현함:
$$\Pr(\mathbf{x}) = \int \Pr(\mathbf{x}, \mathbf{z}) d\mathbf{z} = \int \Pr(\mathbf{x} | \mathbf{z}) \Pr(\mathbf{z}) d\mathbf{z}$$
- **이점:** 조건부 우도 $\Pr(\mathbf{x}|\mathbf{z})$와 사전 분포 $\Pr(\mathbf{z})$를 각각 매우 단순한 분포로 선택하더라도, 이를 적분(또는 합산)하면 매우 복잡한 다봉(multi-modal) 분포 $\Pr(\mathbf{x})$를 표현할 수 있음.
- *예시 — 가우시안 혼합 모델 (Mixture of Gaussians, MoG, Figure 17.1):* 잠재 변수 $z \in \{1, \dots, N\}$가 이산 범주형 분포 $\Pr(z=n) = \lambda_n$을 따르고 $\Pr(x|z=n) = \text{Norm}_x[\mu_n, \sigma_n^2]$일 때, 주변화 합산 $\Pr(x) = \sum_{n=1}^N \lambda_n \text{Norm}_x[\mu_n, \sigma_n^2]$는 복잡한 다봉 곡선을 만듦.

### ② 비선형 잠재 변수 모델 (Nonlinear Latent Variable Model, Figure 17.2)
데이터 $\mathbf{x}$와 저차원 잠재 변수 $\mathbf{z}$가 모두 연속형 다변량 변수인 모델:
1. **사전 분포 (Prior):** 표준 다변량 정규분포로 설정:
   $$\Pr(\mathbf{z}) = \text{Norm}_{\mathbf{z}}[\mathbf{0}, \mathbf{I}]$$
2. **조건부 우도 (Likelihood):** 평균이 심층 신경망 $\mathbf{f}[\mathbf{z}, \boldsymbol{\phi}]$이고 공분산이 구형(spherical) $\sigma^2 \mathbf{I}$인 정규분포로 설정:
   $$\Pr(\mathbf{x} | \mathbf{z}, \boldsymbol{\phi}) = \text{Norm}_{\mathbf{x}}\big[ \mathbf{f}[\mathbf{z}, \boldsymbol{\phi}], \sigma^2 \mathbf{I} \big]$$
3. **데이터 확률 분포 (무한 가우시안 혼합):**
   $$\Pr(\mathbf{x} | \boldsymbol{\phi}) = \int \Pr(\mathbf{x} | \mathbf{z}, \boldsymbol{\phi}) \Pr(\mathbf{z}) d\mathbf{z} = \int \text{Norm}_{\mathbf{x}}\big[ \mathbf{f}[\mathbf{z}, \boldsymbol{\phi}], \sigma^2 \mathbf{I} \big] \cdot \text{Norm}_{\mathbf{z}}[\mathbf{0}, \mathbf{I}] d\mathbf{z}$$
   - 이는 서로 다른 평균 $\mathbf{f}[\mathbf{z}, \boldsymbol{\phi}]$를 가진 무수히 많은 구형 가우시안들을 $\Pr(\mathbf{z})$의 가중치로 더한 **무한 가우시안 혼합(Infinite mixture of Gaussians)** 으로 볼 수 있음 (Figure 17.2).
- **새로운 샘플 생성 — 조상 샘플링 (Ancestral Sampling, Figure 17.3):**
  생성 과정은 매우 간단함: ① 사전 분포 $\Pr(\mathbf{z}) = \text{Norm}_{\mathbf{z}}[\mathbf{0}, \mathbf{I}]$에서 $\mathbf{z}^*$를 뽑고, ② 신경망으로 $\mathbf{f}[\mathbf{z}^*, \boldsymbol{\phi}]$를 계산한 뒤, ③ $\text{Norm}_{\mathbf{x}}\big[\mathbf{f}[\mathbf{z}^*, \boldsymbol{\phi}], \sigma^2 \mathbf{I}\big]$에서 최종 $\mathbf{x}^*$를 샘플링함(보통은 노이즈를 더하지 않고 평균 $\mathbf{f}[\mathbf{z}^*, \boldsymbol{\phi}]$ 자체를 출력함).

---

## 17.3 ~ 17.4 학습의 난제와 증거 하한 (Evidence Lower Bound, ELBO)

### ① 왜 직접 최대우도 학습이 불가능한가?
학습 데이터 $\{\mathbf{x}_i\}_{i=1}^I$의 로그 우도 합 $\sum_{i=1}^I \log[\Pr(\mathbf{x}_i|\boldsymbol{\phi})]$를 최대화하려면 식 (17.7)의 적분 $\Pr(\mathbf{x}_i|\boldsymbol{\phi}) = \int \text{Norm}_{\mathbf{x}_i}[\mathbf{f}[\mathbf{z}, \boldsymbol{\phi}], \sigma^2\mathbf{I}]\text{Norm}_{\mathbf{z}}[\mathbf{0}, \mathbf{I}]d\mathbf{z}$를 계산해야 하지만, $\mathbf{f}[\mathbf{z}, \boldsymbol{\phi}]$가 복잡한 비선형 신경망이므로 **이 적분은 닫힌 형태(closed-form)의 해가 존재하지 않아 직접 계산이 불가능(Intractable)** 함!

### ② 젠센 부등식(Jensen's Inequality)과 ELBO 유도 (Figure 17.4 ~ 17.6)
로그 우도를 직접 최대화하는 대신, 로그 우도보다 항상 작거나 같은 **하한(Lower bound) 함수** 를 정의하여 이를 최대화함.
- **젠센 부등식 (Jensen's Inequality):** 로그 함수 $\log[\bullet]$처럼 위로 볼록한 **오목 함수(Concave function — 곡선 위 임의의 두 점을 잇는 현이 항상 곡선 아래에 위치, 2계 도함수가 음수)** 에 대해, **기댓값의 함수값은 함수값의 기댓값보다 항상 크거나 같음** (Figure 17.4~17.5):
  $$\log\Big[ \mathbb{E}[y] \Big] \ge \mathbb{E}\Big[ \log[y] \Big] \quad \Longleftrightarrow \quad \log\left[ \int \Pr(\mathbf{y}) h[\mathbf{y}] d\mathbf{y} \right] \ge \int \Pr(\mathbf{y}) \log\big[ h[\mathbf{y}] \big] d\mathbf{y}$$
- **증거 하한 (ELBO) 유도:**
  로그 우도 적분식 내부에 잠재 변수 $\mathbf{z}$에 대한 임의의 보조 확률 분포 $q(\mathbf{z}|\boldsymbol{\theta})$를 곱하고 나눈 뒤 젠센 부등식을 적용함:
  $$\begin{aligned}
  \log\big[\Pr(\mathbf{x} | \boldsymbol{\phi})\big] &= \log\left[ \int \Pr(\mathbf{x}, \mathbf{z} | \boldsymbol{\phi}) d\mathbf{z} \right] = \log\left[ \int q(\mathbf{z} | \boldsymbol{\theta}) \frac{\Pr(\mathbf{x}, \mathbf{z} | \boldsymbol{\phi})}{q(\mathbf{z} | \boldsymbol{\theta})} d\mathbf{z} \right] \\
  &\ge \int q(\mathbf{z} | \boldsymbol{\theta}) \log\left[ \frac{\Pr(\mathbf{x}, \mathbf{z} | \boldsymbol{\phi})}{q(\mathbf{z} | \boldsymbol{\theta})} \right] d\mathbf{z} = \text{ELBO}[\boldsymbol{\theta}, \boldsymbol{\phi}]
  \end{aligned}$$
  - 베이즈 정리에서 $\Pr(\mathbf{x}|\boldsymbol{\phi})$를 증거(Evidence)라고 부르므로 이 우변의 하한을 **증거 하한(Evidence Lower Bound, ELBO)** 이라 부름.
  - 학습 시 $\boldsymbol{\theta}$를 바꾸면 하한 곡선 자체가 원래 로그 우도 곡선 쪽으로 위로 밀려 올라가고(Figure 17.6a), $\boldsymbol{\phi}$를 바꾸면 하한 곡선을 따라 최댓값 방향으로 올라감(Figure 17.6b).

### ③ ELBO의 핵심 성질 2가지 (ELBO Properties)
1. **하한의 촘촘함 (Tightness of Bound)과 사후 분포 $\Pr(\mathbf{z}|\mathbf{x}, \boldsymbol{\phi})$ (Figure 17.7):**
   ELBO 식의 분자 $\Pr(\mathbf{x}, \mathbf{z}|\boldsymbol{\phi})$를 조건부 확률 $\Pr(\mathbf{z}|\mathbf{x}, \boldsymbol{\phi})\Pr(\mathbf{x}|\boldsymbol{\phi})$로 분해하여 정리하면:
   $$\begin{aligned}
   \text{ELBO}[\boldsymbol{\theta}, \boldsymbol{\phi}] &= \int q(\mathbf{z}|\boldsymbol{\theta}) \log\big[\Pr(\mathbf{x}|\boldsymbol{\phi})\big] d\mathbf{z} + \int q(\mathbf{z}|\boldsymbol{\theta}) \log\left[ \frac{\Pr(\mathbf{z}|\mathbf{x}, \boldsymbol{\phi})}{q(\mathbf{z}|\boldsymbol{\theta})} \right] d\mathbf{z} \\
   &= \log\big[\Pr(\mathbf{x} | \boldsymbol{\phi})\big] - D_{KL}\Big[ q(\mathbf{z} | \boldsymbol{\theta}) \;\Big\Vert\; \Pr(\mathbf{z} | \mathbf{x}, \boldsymbol{\phi}) \Big]
   \end{aligned}$$
   - 즉, **$\text{ELBO}$는 원래의 로그 우도에서 보조 분포 $q(\mathbf{z}|\boldsymbol{\theta})$와 실제 사후 분포 $\Pr(\mathbf{z}|\mathbf{x}, \boldsymbol{\phi})$ 사이의 KL 발산을 뺀 값** 임!
   - KL 발산은 항상 $0$ 이상이므로 ELBO는 항상 로그 우도의 하한이 되며, **$q(\mathbf{z}|\boldsymbol{\theta}) = \Pr(\mathbf{z}|\mathbf{x}, \boldsymbol{\phi})$일 때 KL 발산이 $0$이 되어 하한이 실제 로그 우도와 완벽히 일치(Tight)** 함.
2. **실제 VAE 손실 함수로 쓰이는 형태: [재구성 손실 $-$ 사전 분포와의 KL 거리]:**
   이번에는 분자 $\Pr(\mathbf{x}, \mathbf{z}|\boldsymbol{\phi})$를 $\Pr(\mathbf{x}|\mathbf{z}, \boldsymbol{\phi})\Pr(\mathbf{z})$로 분해하면:
   $$\text{ELBO}[\boldsymbol{\theta}, \boldsymbol{\phi}] = \underbrace{\int q(\mathbf{z} | \boldsymbol{\theta}) \log\big[ \Pr(\mathbf{x} | \mathbf{z}, \boldsymbol{\phi}) \big] d\mathbf{z}}_{\text{재구성 항 (Reconstruction term)}} - \underbrace{D_{KL}\Big[ q(\mathbf{z} | \boldsymbol{\theta}) \;\Big\Vert\; \Pr(\mathbf{z}) \Big]}_{\text{사전 분포와의 일치 항 (Prior matching)}}$$
   - 첫 번째 항은 잠재 변수 $\mathbf{z}$로부터 원본 데이터 $\mathbf{x}$를 얼마나 잘 복원하는지를 측정하는 **재구성 손실(Reconstruction loss)** 이고, 두 번째 항은 보조 분포 $q(\mathbf{z}|\boldsymbol{\theta})$가 사전 분포 $\Pr(\mathbf{z})$에서 너무 벗어나지 않게 묶어두는 정규화 항임.

---

## 17.5 ~ 17.7 변분 근사, VAE 아키텍처, 그리고 재매개변수화 트릭

### ① 변분 근사 (Variational Approximation, Figure 17.8)
- ELBO를 촘촘하게 만들려면 $q(\mathbf{z}|\boldsymbol{\theta})$를 실제 사후 분포 $\Pr(\mathbf{z}|\mathbf{x}, \boldsymbol{\phi}) = \frac{\Pr(\mathbf{x}|\mathbf{z}, \boldsymbol{\phi})\Pr(\mathbf{z})}{\Pr(\mathbf{x}|\boldsymbol{\phi})}$로 설정해야 하지만, 분모 $\Pr(\mathbf{x}|\boldsymbol{\phi})$를 계산할 수 없으므로 사후 분포 역시 정확히 구할 수 없음.
- **변분 근사:** 실제 사후 분포 $\Pr(\mathbf{z}|\mathbf{x}, \boldsymbol{\phi})$를 다루기 쉬운 단순한 분포(평균 $\boldsymbol{\mu}$, 대각 공분산 $\boldsymbol{\Sigma}$를 갖는 다변량 정규분포)로 근사하되, 최적의 사후 분포는 입력 데이터 $\mathbf{x}$에 따라 달라지므로 **두 번째 신경망 $\mathbf{g}[\mathbf{x}, \boldsymbol{\theta}]$ (인코더)** 가 입력 $\mathbf{x}$로부터 이 정규분포의 평균과 공분산을 예측하게 함 (**분할 추론, Amortized inference**):
  $$q(\mathbf{z} | \mathbf{x}, \boldsymbol{\theta}) = \text{Norm}_{\mathbf{z}}\Big[ \mathbf{g}_{\boldsymbol{\mu}}[\mathbf{x}, \boldsymbol{\theta}], \mathbf{g}_{\boldsymbol{\Sigma}}[\mathbf{x}, \boldsymbol{\theta}] \Big]$$

### ② 변분 오토인코더 (The Variational Autoencoder)의 계산과 수식 (Figure 17.9)
이제 식 (17.21)의 ELBO 두 항을 실제로 계산하는 방법:
1. **첫 번째 항 (몬테카를로 단일 샘플 근사):**
   $\int q(\mathbf{z}|\mathbf{x}, \boldsymbol{\theta})\log[\Pr(\mathbf{x}|\mathbf{z}, \boldsymbol{\phi})]d\mathbf{z}$는 $q(\mathbf{z}|\mathbf{x}, \boldsymbol{\theta})$에 대한 기댓값이므로, 인코더 분포 $q(\mathbf{z}|\mathbf{x}, \boldsymbol{\theta})$에서 **단 1개의 샘플 $\mathbf{z}^*$** 를 뽑아 근사함:
   $$\text{ELBO}[\boldsymbol{\theta}, \boldsymbol{\phi}] \approx \log\big[ \Pr(\mathbf{x} | \mathbf{z}^*, \boldsymbol{\phi}) \big] - D_{KL}\Big[ q(\mathbf{z} | \mathbf{x}, \boldsymbol{\theta}) \;\Big\Vert\; \Pr(\mathbf{z}) \Big]$$
2. **두 번째 항 (두 정규분포 간 KL 발산의 닫힌 해):**
   변분 분포 $q(\mathbf{z}|\mathbf{x}, \boldsymbol{\theta}) = \text{Norm}_{\mathbf{z}}[\boldsymbol{\mu}, \boldsymbol{\Sigma}]$와 표준 정규 사전 분포 $\Pr(\mathbf{z}) = \text{Norm}_{\mathbf{z}}[\mathbf{0}, \mathbf{I}]$ 사이의 KL 발산은 적분 없이 정확한 대수 공식으로 계산됨 ($D_z$는 잠재 공간 차원):
   $$D_{KL}\Big[ q(\mathbf{z} | \mathbf{x}, \boldsymbol{\theta}) \;\Big\Vert\; \Pr(\mathbf{z}) \Big] = \frac{1}{2} \Big( \text{Tr}[\boldsymbol{\Sigma}] + \boldsymbol{\mu}^T \boldsymbol{\mu} - D_z - \log\big[\det[\boldsymbol{\Sigma}]\big] \Big)$$
- **왜 이름이 '변분 오토인코더'인가? (Figure 17.9):**
  - 사후 분포를 가우시안으로 근사하므로 **변분(Variational)** 이고, 입력 $\mathbf{x}$를 **인코더($\mathbf{g}[\mathbf{x}, \boldsymbol{\theta}]$)** 에 넣어 저차원 잠재 변수 $\mathbf{z}^*$로 압축한 뒤 다시 **디코더($\mathbf{f}[\mathbf{z}^*, \boldsymbol{\phi}]$)** 에 통과시켜 원본 $\mathbf{x}$를 복원하는 구조이므로 **오토인코더(Autoencoder)** 라 부름.

### ③ 재매개변수화 트릭 (The Reparameterization Trick, Figure 17.11)
- **문제점:** 네트워크 중간에 확률 분포 $q(\mathbf{z}|\mathbf{x}, \boldsymbol{\theta}) = \text{Norm}_{\mathbf{z}}[\boldsymbol{\mu}, \boldsymbol{\Sigma}]$로부터 **무작위 샘플 $\mathbf{z}^*$를 뽑는 확률적(stochastic) 연산** 이 들어 있어서, 역전파(Backpropagation) 시 이 샘플링 노드를 통과해 앞쪽 인코더 파라미터 $\boldsymbol{\theta}$로 미분(그래디언트)을 전달할 수 없음!
- **해결책:** 확률적 샘플링 과정을 주 계산 파이프라인 바깥의 별도 분기로 빼내어, 파라미터가 전혀 없는 표준 정규분포 $\text{Norm}_{\boldsymbol{\epsilon}}[\mathbf{0}, \mathbf{I}]$에서 노이즈 **$\boldsymbol{\epsilon}^*$** 를 뽑은 뒤 결정론적(deterministic) 수식으로 $\mathbf{z}^*$를 계산함:
  $$\mathbf{z}^* = \boldsymbol{\mu} + \boldsymbol{\Sigma}^{1/2} \boldsymbol{\epsilon}^* \quad \big(\text{where } \boldsymbol{\epsilon}^* \sim \text{Norm}_{\boldsymbol{\epsilon}}[\mathbf{0}, \mathbf{I}]\big)$$
- 이렇게 하면 역전파 그래디언트가 확률적 노이즈 분기($\boldsymbol{\epsilon}^*$)로 갈 필요 없이 $\boldsymbol{\mu}$와 $\boldsymbol{\Sigma}^{1/2}$를 통해 인코더 $\boldsymbol{\theta}$로 매끄럽게 흐를 수 있음!

---

## 17.8 VAE의 4대 응용과 잠재 공간 분리 (Applications & Disentanglement)

### ① 중요도 샘플링을 이용한 샘플 확률 근사 (Approximating Sample Probability)
- 새로운 데이터 $\mathbf{x}$의 확률 $\Pr(\mathbf{x}) = \int \Pr(\mathbf{x}|\mathbf{z})\Pr(\mathbf{z})d\mathbf{z}$를 사전 분포 $\Pr(\mathbf{z})$에서 무작위로 많이 뽑아 평균 내면, 고차원 공간(차원의 저주)에서는 거의 모든 $\mathbf{z}_n$에서 $\Pr(\mathbf{x}|\mathbf{z}_n) \approx 0$이 되어 추정이 불가능함.
- **중요도 샘플링 (Importance Sampling):** $\mathbf{x}$가 생성되었을 법한 높은 우도 영역을 잘 알고 있는 **인코더의 변분 사후 분포 $q(\mathbf{z}|\mathbf{x})$에서 샘플 $\mathbf{z}_n$들을 뽑고**, 대신 확률 비율 $\frac{\Pr(\mathbf{z}_n)}{q(\mathbf{z}_n|\mathbf{x})}$를 곱해 보정함으로써 훨씬 적은 샘플로도 $\Pr(\mathbf{x})$를 정밀하게 추정할 수 있음:
  $$\Pr(\mathbf{x}) = \int \frac{\Pr(\mathbf{x}|\mathbf{z})\Pr(\mathbf{z})}{q(\mathbf{z}|\mathbf{x})} q(\mathbf{z}|\mathbf{x}) d\mathbf{z} \approx \frac{1}{N} \sum_{n=1}^{N} \frac{\Pr(\mathbf{x}|\mathbf{z}_n)\Pr(\mathbf{z}_n)}{q(\mathbf{z}_n|\mathbf{x})}$$

### ② 이미지 생성과 흐릿함(Blurriness) 문제, 그리고 계층적 VAE (Figure 17.12)
- 기본(Vanilla) VAE가 생성한 이미지는 대체로 **흐릿한(blurry)** 경향이 있는데, 이는 픽셀 간 독립을 가정한 단순한 구형 가우시안 노이즈 모델($\sigma^2\mathbf{I}$)과 가우시안 사전/사후 분포의 한계 때문임.
- **개선 방법:** 사전 분포 $\Pr(\mathbf{z})$ 대신 모든 학습 데이터의 사후 분포 평균인 **집계 사후 분포(Aggregated posterior) $q(\mathbf{z}|\boldsymbol{\theta}) = \frac{1}{I}\sum_i q(\mathbf{z}|\mathbf{x}_i, \boldsymbol{\theta})$** 에서 샘플링하거나, 잠재 변수가 또 다른 잠재 변수를 생성하는 **계층적 사전 분포(Hierarchical priors — 예: NVAE, 그리고 Chapter 18의 확산 모델)** 를 사용하면 GAN 못지않은 고화질 이미지를 생성할 수 있음 (Figure 17.12d).

### ③ 재합성(Resynthesis)과 구면 선형 보간(Slerp) (Figure 17.13)
- GAN과 달리 VAE는 **인코더** 가 이미 존재하므로 실제 이미지를 잠재 공간으로 투영하기가 매우 쉬움.
- '웃는 얼굴' 그룹의 잠재 벡터 평균에서 '무표정 얼굴' 그룹의 잠재 벡터 평균을 빼서 **'미소 방향 벡터'** 를 구한 뒤, 새로운 얼굴의 잠재 벡터에 더해주고 디코더로 복원(**재합성, Resynthesis**)하면 표정만 자연스럽게 바꿀 수 있음.
- **구면 선형 보간 (Spherical Linear Interpolation, Slerp):** 고차원 정규분포에서 샘플들은 원점 근처가 아니라 일정 반지름의 **구면 껍질(Typical set, Ch 8)** 위에 모여 있으므로, 두 잠재 벡터 사이를 직선으로 보간하면(구 내부로 땅굴을 파고 지나가면) 전형적 집합을 벗어나 품질이 떨어짐. 따라서 **구의 표면을 따라 호(arc)를 그리며 보간하는 Slerp** 를 사용함.

### ④ 잠재 공간의 분리 (Disentanglement: $\beta$-VAE & Total Correlation VAE, Figure 17.14)
레이블 없이도 잠재 공간 $\mathbf{z}$의 각 좌표축이 회전, 크기, 다리 모양 같은 **독립적인 실세계 속성 하나씩에 대응** 하도록 강제하기 위해 손실 함수에 정규화 항을 추가함:
- **$\beta$-VAE (Higgins et al., 2017):** ELBO의 두 번째 항(사전 분포와의 KL 발산)에 **$\beta > 1$의 큰 가중치** 를 곱함:
  $$\text{ELBO}_{\beta}[\boldsymbol{\theta}, \boldsymbol{\phi}] \approx \log\big[\Pr(\mathbf{x} | \mathbf{z}^*, \boldsymbol{\phi})\big] - \beta \cdot D_{KL}\Big[ q(\mathbf{z} | \mathbf{x}, \boldsymbol{\theta}) \;\Big\Vert\; \Pr(\mathbf{z}) \Big]$$
  - 사전 분포 $\Pr(\mathbf{z}) = \text{Norm}_{\mathbf{z}}[\mathbf{0}, \mathbf{I}]$는 각 차원이 서로 완전히 독립(단위 공분산 행렬)이므로, 이 KL 페널티를 강하게 줄수록 학습된 잠재 차원들도 서로 상관관계가 없는 독립적인 속성으로 분리됨.
- **총 상관관계 VAE (Total Correlation VAE, Figure 17.14):** 집계 사후 분포 $q(\mathbf{z}|\boldsymbol{\theta})$와 그 주변 분포들의 곱 $\prod_d q(z_d|\boldsymbol{\theta})$ 사이의 거리(Total correlation)를 직접 최소화하여 의자의 회전 각도, 전체 크기, 회전의자 다리 형태 등을 각각의 잠재 차원으로 깔끔하게 분리해 냄.

---

## 17.9 참고 노트 (Notes) 및 연습문제 핵심 포인트

### ① PCA, 일반 오토인코더, EM 알고리즘과 VAE의 관계
- **PCA 및 일반 오토인코더와의 관계:** 확률 모델이 아닌 일반 결정론적 오토인코더에서 인코더와 디코더가 선형 변환이면 **주성분 분석(PCA)** 과 같음. PCA의 재구성에 구형 가우시안 노이즈 $\sigma^2\mathbf{I}$를 더한 확률 모델이 **확률적 PCA(Probabilistic PCA)** (대각 노이즈면 인자 분석 Factor Analysis)이며, 이 확률적 PCA의 인코더와 디코더를 비선형 신경망으로 확장한 것이 바로 **VAE** 임.
- **기댓값 최대화 (Expectation-Maximization, EM) 알고리즘 (Figure 17.15):**
  - 가우시안 혼합 모델(MoG)처럼 실제 사후 분포 $\Pr(\mathbf{z}|\mathbf{x}, \boldsymbol{\phi})$를 닫힌 형태로 정확히 계산할 수 있는 경우에는 변분 근사 네트워크 없이 **E-스텝** ($q(\mathbf{z}) \leftarrow \Pr(\mathbf{z}|\mathbf{x}, \boldsymbol{\phi})$로 두어 하한 곡선이 실제 로그 우도 곡선에 완벽히 접하게 함)과 **M-스텝** ($\boldsymbol{\phi}$를 업데이트해 하한 곡선 최대화)을 교대로 반복하는 **EM 알고리즘** 으로 학습할 수 있음.
- **VAE의 대표적 학습 문제 2가지:**
  1. **사후 분포 붕괴 (Posterior Collapse):** 디코더(특히 PixelCNN 같은 강력한 자기회귀 디코더)가 너무 표현력이 좋을 때, 인코더가 입력 $\mathbf{x}$를 무시하고 항상 사전 분포 $q(\mathbf{z}|\mathbf{x}) = \Pr(\mathbf{z})$만 출력해 버리고 디코더도 $\mathbf{z}$를 무시하는 현상 (**정보 선호 문제, Information preference problem**). 학습 초기에 KL 항의 가중치를 $0$에서 $1$로 서서히 올리는 **KL 어닐링(annealing)** 이나 이산 잠재 공간(**VQ-VAE**), 상호정보량을 높이는 **InfoVAE** 등으로 해결함.
  2. **잠재 공간의 구멍 (Holes in Latent Space):** 집계 사후 분포가 사전 분포를 완전히 채우지 못해 빈 공간에서 샘플링할 때 비현실적인 결과가 나오는 문제.

### ② 주요 연습문제 (Problems) 포인트
- **Problem 17.2 & 17.3 (젠센 부등식과 분산의 비음수성 증명):**
  - $g[x] = \log[x]$의 2계 도함수는 $g''[x] = -1/x^2 \le 0$이므로 모든 양수 구간에서 오목(concave) 함수임.
  - 반대로 $g[x] = x^2$은 $g''[x] = 2 \ge 0$이므로 아래로 볼록(convex) 함수이며, 볼록 함수에 대한 젠센 부등식은 부등호 방향이 반대가 됨($g[\mathbb{E}[x]] \le \mathbb{E}[g[x]]$). 따라서 **$\big(\mathbb{E}[x]\big)^2 \le \mathbb{E}[x^2]$** 이 항상 성립하며(즉, 분산 $\text{Var}[x] = \mathbb{E}[x^2] - \mathbb{E}[x]^2 \ge 0$), 평균의 제곱은 절대 2차 모멘트보다 클 수 없음.
- **Problem 17.5 (재매개변수화 트릭의 대안 — REINFORCE / 점수 함수 추정량):**
  - 확률 분포가 미분 불가능하거나 이산 변수여서 재매개변수화 트릭을 쓸 수 없을 때는 로그 미분 항등식 $\frac{\partial \Pr(\mathbf{x}|\boldsymbol{\phi})}{\partial \boldsymbol{\phi}} = \Pr(\mathbf{x}|\boldsymbol{\phi})\frac{\partial \log[\Pr(\mathbf{x}|\boldsymbol{\phi})]}{\partial \boldsymbol{\phi}}$을 이용하여 기댓값의 미분을 다음과 같이 구할 수 있음:
    $$\frac{\partial}{\partial \boldsymbol{\phi}} \mathbb{E}_{\Pr(\mathbf{x}|\boldsymbol{\phi})}\big[f[\mathbf{x}]\big] = \mathbb{E}_{\Pr(\mathbf{x}|\boldsymbol{\phi})}\left[ f[\mathbf{x}] \frac{\partial}{\partial \boldsymbol{\phi}}\log\big[\Pr(\mathbf{x}|\boldsymbol{\phi})\big] \right] \approx \frac{1}{I}\sum_{i=1}^{I} f[\mathbf{x}_i]\frac{\partial}{\partial \boldsymbol{\phi}}\log\big[\Pr(\mathbf{x}_i|\boldsymbol{\phi})\big]$$
  - 이를 **REINFORCE 알고리즘** (Chapter 19 강화 학습의 정책 그래디언트 핵심 원리!) 또는 **점수 함수 추정량(Score function estimator)** 이라 부르며, 재매개변수화 트릭보다 추정량의 분산(Variance)이 훨씬 크다는 단점이 있음.
