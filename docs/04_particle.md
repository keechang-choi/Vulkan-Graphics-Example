# Particle

## 개요

Vulkan Compute Shader를 활용한 GPU 기반 파티클 시스템. N-body 중력 시뮬레이션, glTF 모델 메시 어트랙터, 컴퓨트 셰이더 스키닝을 모두 포함하며, 파티클 궤적 시각화(Tail)까지 구현한다.

## 핵심 개념

- **Compute Shader 기반 물리 시뮬레이션** (그래픽스 큐와 분리된 컴퓨트 큐 사용)
- **수치 적분 방법 선택** — Euler, RK4 등 (`integrator` 파라미터)
- **Specialization Constants** — 워크그룹 크기, 공유 메모리 크기를 컴파일 시 최적화
- **파티클 Tail(궤적)** — 링버퍼 구조로 이전 위치를 저장하여 꼬리 시각화
- **Compute Skinning** — GPU에서 애니메이션 정점을 계산 후 파티클에 어트랙터로 활용

## 데이터 구조

```cpp
struct Particle {
    glm::vec4 pos;
    glm::vec4 vel;
    glm::vec4 pk[4];  // RK4 중간값
    glm::vec4 vk[4];
    glm::vec4 attractionWeight;
};

struct SpecializationData {
    uint32_t sharedDataSize;  // 공유 메모리 크기
    uint32_t integrator;      // 적분 방법
    uint32_t integrateStep;
    uint32_t localSizeX;      // 워크그룹 크기
};
```

## 컴퓨트 파이프라인

| 파이프라인 | 역할 |
|-----------|------|
| `pipelineCalculate` | 파티클 간 힘 계산 (공유 메모리 활용) |
| `pipelineIntegrate` | 위치/속도 적분 |
| `pipelineModelAnimate` | glTF 스키닝 계산 |
| `pipelineModelCalculate` | 모델 메시 어트랙터 힘 계산 |
| `pipelineModelIntegrate` | 모델 어트랙터 기반 적분 |

## 셰이더

| 파일 | 역할 |
|------|------|
| `particle_calculate.comp` | N-body 힘 계산 |
| `particle_integrate.comp` | 위치 적분 |
| `particle_model_calculate.comp` | 메시 어트랙터 힘 |
| `particle_model_integrate.comp` | 메시 기반 적분 |
| `model_animate.comp` | GPU 스키닝 |
| `particle.vert/frag` | 파티클 포인트 렌더링 |
| `tail.vert/frag` | 궤적 라인 렌더링 |

## 동기화 구조

```
Compute Queue ──semaphore──► Graphics Queue
     ▲                            │
     └────────semaphore───────────┘
```

- 그래픽스/컴퓨트 큐 간 세마포어로 버퍼 접근 동기화

## 주요 설정 옵션 (Options)

| 옵션 | 설명 |
|------|------|
| `numParticles` | 파티클 수 (기본 24576) |
| `numAttractors` | 어트랙터 수 |
| `integrator` | 적분 방법 (1=Euler, 2=midpoint, 4=RK4, 5=symplectic Euler, 6=Verlet, 8=4차 symplectic) |
| `tailSize` | 궤적 길이 |
| `attractionType` | 어트랙션 유형 선택 |
| `gravity`, `power`, `soften` | 물리 파라미터 |

## 프리셋

`--preset <이름>`으로 실행하거나 UI의 Settings 맨 위에서 고른다. UI에서 고르면 그 설정으로
다시 시작한다. 다른 옵션을 함께 주면 그 값이 프리셋보다 우선한다
(예: `--preset orbit --power 1.4`).

값은 블로그 글의 캡처에 찍힌 설정 패널에서 가져왔다. 시점은 새로 정했다. "프레임"은
`.\dev shot particle --preset <이름> --frames <프레임>`으로 캡처할 때 알맞은 값이다.

| 이름 | 내용 | 프레임 |
|---|---|---|
| `default` | 여섯 무리가 서로 끌어당김 | 120 |
| `orbit` | 질량이 같은 두 물체의 원 궤도 (시뮬레이션 검증용) | 300 |
| `rosette` | 역제곱 법칙이 아닐 때(`power` 0.8) 회전하는 타원 궤도 | 6000 |
| `euler-drift` | 같은 원 궤도를 Euler로 적분해 에너지가 늘며 벌어지는 모습 | 2400 |
| `burst` | 여섯 무리가 긴 꼬리를 남기며 뭉침 | 150 |
| `yin-yang` | 서로를 쫓는 두 무리 | 300 |
| `apple` | 사과 표면으로 모이는 입자 약 105만 개 | 700 |
| `fox` | 달리는 여우 | 700 |
| `fox-trail` | 적은 입자와 긴 꼬리로 그린 여우 | 700 |
| `ship` | 네 가지 색의 범선 | 900 |

블로그와 다른 값: `rosette`(배속 0.5 → 0.1)와 `euler-drift`(1.0 → 0.1)는 배속을 낮췄다.
적분 간격이 프레임 시간에 비례하는데, 원래 캡처는 약 1000fps로 실행한 것이라 60fps에서 같은
배속을 쓰면 오차가 훨씬 크다.
