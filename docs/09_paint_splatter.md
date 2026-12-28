# Paint Splatter

## 개요

GPU **Position Based Fluids (PBF, Macklin & Müller 2013)** 기반의 물감 시뮬레이션.
스포이드(spoid)에서 떨어진 물감 방울이 3D로 낙하·충돌·튀어오르며, 바닥(캔버스)에
닿는 순간 색을 영구 누적 텍스처에 입힌다. 누적된 그림은 PNG로 저장할 수 있다.
컴퓨트 큐에서 PBF 솔버가 살아있는 입자를 굴리고, 그래픽스 큐에서 캔버스 텍스처와
입자를 렌더한다 (`particle`/`cloth` 예제의 컴퓨트↔그래픽스 동기화 패턴을 그대로 따름).

설계/이론 문서:
- 설계 스펙: `docs/superpowers/specs/2026-05-31-paint-splatter-pbf-design.md` (Phase 1),
  `docs/superpowers/specs/2026-06-03-paint-splatter-cohesion-crown-design.md` (M8)
- 디버깅 기록: `docs/paint_splatter_debug_log.md`
- 레퍼런스 분석(CPU PBF 대조): `docs/paint_splatter_pbf_reference_analysis.md`

## 핵심 개념

- **PBF (위치 기반 유체)** — 밀도 제약(비압축성)을 위치 보정으로 직접 푸는 방식.
  3D MAC 그리드/압력 투영 없이 GPU 친화적이며, `pbd`의 공간 해시 패턴을 컴퓨트로 포팅.
- **이중 레이어** — (L1) 살아있는 PBF 입자, (L2) 영구 캔버스 누적 텍스처(그림).
- **퇴적(deposit) + 건조(dry)** — 바닥 근처 입자가 색을 캔버스에 stamp하고, wetness를
  소진하면 "흡수"되어 GPU compaction으로 제거됨 → 입자 수가 유계로 유지된다.
- **월드 규약(고정)** — 이 엔진은 화면 위 = 월드 **−Y**로 렌더한다. 따라서 중력은
  **+Y**(화면 아래), 캔버스 바닥은 y=0의 X-Z 평면, 유체/스포이드는 y<0에 산다.
- **응집 + 크라운 (M8)** — 방울이 낙하 중 뭉쳐 있다가 충돌 시 radial하게 퍼지도록
  한 튜닝 마일스톤. CPU 레퍼런스 대조로 파라미터를 보정했다(아래 "M8" 절).
- **연속 분사 stream (M8)** — 이동하는 스포이드에서 매 프레임 연속 분사 + 경로 sweep으로
  빠른 스트로크도 점이 아닌 끊김 없는 줄로 그려진다.

## 데이터 구조

```cpp
// 살아있는 입자 (std430, 96B; 이후 추가된 shapeA/B는 렌더용 타원체). pos.w = wetness(건조/제거 신호), vel.w = rho/rho0(디버그)
struct Particle { glm::vec4 pos, vel, predict, color; };

// 모든 PBF 컴퓨트 패스가 공유하는 UBO (std140, 208B; 아래는 발췌)
struct ComputeUbo {
  float dt; uint particleCount; float gravity, h;      // h = smoothing radius = 그리드 셀
  glm::vec4 canvasMin, canvasMax; glm::ivec4 gridDim;  // 도메인 박스 + 그리드
  float rho0, epsCFM, scorrK, scorrDq, scorrN, xsphC;  // PBF 상수
  float kPoly6, kSpiky, scorrDenom;                    // 커널 상수(호스트 계산)
  float velDamp, velClampFactor, solverRelax;          // 안정화
  uint  frame; float dryRate, depositStrength, depositHeight, depositRadius, drySettle;
  float cohesionFloor;  // M8: 경계 있는 부호 제약 C=max(rho/rho0-1, -cohesionFloor)
  float dpClampFactor;  // M8: Δp clamp 배수(<=0이면 끔)
};

// 스포이드(호스트 POD). holeRadius = ball 분사 반경(=방울 크기), amount = 버스트 입자수
struct Spoid { glm::vec3 pos; float holeRadius; glm::vec3 color;
               float emissionVelocity; int amount; float concentration; bool selected;
               glm::vec3 prevPos; float emitAccum; /* stream 런타임 상태 */ };
```

GPU 공유 구조체는 전부 `static_assert(sizeof == N)`로 std140/std430 크기를 못박는다.

## 컴퓨트 파이프라인 (PBF Algorithm 1)

프레임당: `predict(압축)` → `emit` → [substep N회: `integrate → grid → solve iters → finalize`].

| 파이프라인 / 셰이더 | 역할 |
|---|---|
| `pbf_predict` | **compaction**: 이전 프레임(ping-pong) 생존 입자를 atomicAdd로 앞으로 압축, 건조(pos.w≤0) 입자 제거. 프레임당 1회 |
| `emit` | 방울(고른 구 껍질), 연속 줄기, 시작할 때의 젖은 막을 생성 (atomicAdd로 슬롯 확보) |
| `integrate` | **substep마다** 중력 적분 + x* = x + v·dt (M8: predict에서 분리해 진짜 substep을 가능케 함) |
| `grid_count / grid_scan / grid_scatter / grid_order` | 균일 그리드 이웃 탐색. `grid_order`가 셀 안을 입자 id 순으로 정렬해 합산 순서를 고정 |
| `pbf_lambda` | 밀도 제약 λ (Eq.11). M8: `C=max(rho/rho0-1, -cohesionFloor)` 경계 있는 부호 제약 |
| `pbf_delta` | Δp + scorr(표면장력) + 충돌. y만 clamp(바닥/천장), x/z 자유 |
| `pbf_apply` | x* += Δp (Jacobi 분리 적용) |
| `pbf_finalize` | XSPH 점성, 건조, 표면장력, 바닥 마찰, 색 확산, pos 커밋. 캔버스 밖으로 1 이상 떨어진 입자 제거 |
| `pbf_velocity` | v=(x*−x)/dt와 색의 사본 저장. `pbf_finalize`는 이 사본만 읽음 |
| `surface` | 렌더용 타원체 계산. 프레임당 1회 |
| `deposit / resolve` | 마르면서 잃은 물감을 누적 이미지에 더하고 캔버스 색으로 변환 (**그래픽스 큐**에서 dispatch) |

라이브 카운트(`liveCount`)는 컴퓨트 안에서만 읽고/쓰며, ping-pong된 prev 버퍼의 정확한
범위는 GPU 카운터(binding 10)로 읽어 readback 지연과 무관하게 정확하다.

## 셰이더

| 파일 | 역할 |
|---|---|
| `canvas.vert/frag` | 캔버스 쿼드 + 누적 텍스처 샘플 |
| `particle.vert/frag` | 입자 포인트/디스크 렌더 |
| `marker.vert/frag` | 스포이드 마커 |
| `pbf_predict / integrate / grid_* / pbf_lambda / pbf_delta / pbf_apply / pbf_finalize` | PBF 솔버 |
| `emit` | 분사(ball sweep 포함) |
| `deposit` | 캔버스 퇴적 |

## 동기화 구조

```
Compute Queue ──semaphore──► Graphics Queue
     ▲                            │
     └────────semaphore───────────┘
```

- 입자 SSBO는 컴퓨트↔그래픽스 큐 소유권 ping-pong에 참여 (`particle.cpp` 패턴).
- `deposit`는 캔버스 이미지가 그래픽스 소유로 남도록 **그래픽스 큐**에서 실행(이미지 QFOT 회피).
- 디버그 readback 복사는 그래픽스 커맨드 버퍼 안에서 기록해 release/acquire 짝을 깨지 않음.

## M8 — 응집 방울 + 크라운 + 연속 분사

CPU 레퍼런스(`yuki-koyama/position-based-fluids`)와 대조해 커널 수식이 정확함을 확인하고,
파라미터 스케일을 보정한 마일스톤. 핵심:

- **rho0 ↔ emit 간격 일치**: `kParticleSpacing=0.03`(=0.3h)로 방울이 rest density 근처에서
  분사되어 비압축성+표면장력이 살아남. (예전 0.005는 rho0를 8e6으로 띄워 모든 힘을 0으로 만듦)
- **soft constraint**: `epsCFM≈1e5`가 분모를 압도 → λ가 작아 부드럽고 안정 (충돌/과속 폭발 제거).
- **경계 있는 부호 제약**: `cohesionFloor`가 under-dense 입자를 rest density로 당겨 **낙하 중 응집**.
- **XPBD small-steps**: `integrate`를 substep으로 분리, `substeps≈3 / solverIters≈2`,
  `velDamp≈0.36`(레퍼런스 v*=0.999/substep). Δp/CFL clamp는 기본 약하게(크라운 rebound 보존).
- **ball 분사**: `holeRadius`가 방울 반경. **stream 모드**: 매 프레임 `streamRate`만큼 분사 +
  이동 경로 sweep으로 빠른 스트로크 연결. **캔버스 밖**: 입자는 벽에 안 갇히고 자유낙하 후
  캔버스 밖 바닥에 닿으면 제거.

## Phase 2 — PBD 진자 구동 스포이드 + 탑뷰

스포이드를 **n-링크 PBD 진자**(기본 더블 펜듈럼)의 운동에 매달아, 흔들림 × 회전
오프셋으로 하모노그래프/스피로그래프 패턴을 그리는 마일스톤. **호스트 사이드 전용**:
컴퓨트 패스/UBO/GPU 구조체 변경 없이 컨트롤러가 매 프레임 `spoid.pos`만 갱신하고,
기존 PBF/emit/stream/deposit/PNG 경로가 그 값을 그대로 재사용한다. 추가 셰이더는
체인 라인용 `chain_line.{vert,frag}` 둘뿐.

- **PendulumSpoidController**: 키보드 모드와 토글(라디오 버튼). 펜듈럼 모드에서 각
  스포이드는 체인의 한 노드(기본=tip)에 붙어 emit 지점을 따라간다. Phase-1 스포이드
  위치 clamp는 펜듈럼 모드에서 면제(진자 물리가 위치를 소유).
- **PBD 스텝**: predict → 거리 제약(Gauss-Seidel, per-node 역질량) → 속도 갱신 →
  air/joint 감쇠, substep + CFL 속도캡 + 바닥 위 soft-clamp. **순수 PBD**(해석해 폴백
  없음). 노드별 질량 `bobMass<=0` ⇒ 역질량 0 ⇒ **해당 노드 고정(pin)**.
- **회전 오프셋 `(r, angle₀, ω)`**: 부착 노드에서 줄 방향에 수직인 평면 위로 `r`만큼
  떨어진 점을 `ω`로 회전(특이점 가드 포함). 흔들림 × 회전 = 스피로그래프.
- **paintMass 저수조**: stream 분사가 입자당 선형 소모(기본 `kDrain=1e-4`), 0이면 분사
  중단. UI `refill paint`로 리셋.
- **체인 시각화**: 링크는 새 `eLineList` 파이프라인(회색 선), 조인트는 `markerPipeline`
  재사용(노란 점).
- **탑뷰 카메라**: 오비트 카메라는 그대로 두고, 버튼이 현재 시점에서 머리 위
  부감으로 부드럽게(smoothstep) 애니메이션 후 고정. 다시 누르면 오비트로 복귀.
  Save PNG는 카메라와 무관.
- **월드 스케일**: `world scale`(1~4) 노브가 캔버스 + 시뮬 도메인 + 이웃 그리드를
  배율(입자 크기/h/rho0/spacing은 불변)로 키운다. Restart 시 적용(그리드 버퍼는 최대
  배율로 미리 할당 → 재할당/디스크립터 재작성 없이 gridDim/numCells만 갱신). Restart는
  펜듈럼도 초기 상태로 되돌린다.

## 액체 품질 개선 (2026-12)

초기 튜닝 값(M8 절)보다 이 절이 최신이다. 기본값은 `paint_splatter.hpp` 참고.

- **시간 진행**: 고정 substep(1/360초)을 실제 경과 시간만큼 반복한다. 예전에는 렌더
  프레임마다 1/120초를 진행해 속도가 FPS에 좌우됐다. 진자, 분사, 퇴적, 건조도 같은
  시간을 쓴다. 한 프레임의 상한은 1/30초이고, 360fps를 넘으면 실제보다 조금 빨라진다.
- **분사**: 구멍 면적 × 상대 속도로 유량을 제한하고, 한 프레임의 입자마다 분사 시각을
  나눠 준다. rest density를 넘겨 줄기가 터지는 현상을 막는다.
- **솔버**: 속도 복원을 `pbf_velocity`로 분리해 XSPH의 데이터 경쟁을 없앴다. 표면장력
  (Akinci 응집 커널), 바닥 마찰, 입자 간 안료 확산을 `pbf_finalize`에 추가했다.
- **격자 스캔**: 단일 호출 누적합을 1024셀 블록 병렬 스캔으로 교체했다(2026-12-28에 다시 줄임).
- **표면 재구성**: `surface.comp`가 이웃 분포의 공분산으로 입자마다 타원체를 만든다
  (Yu & Turk 2013). `fluid_depth`가 이를 원근에 맞춰 그린다.
- **셰이딩**: 법선과 광원 부호를 바로잡았다. 색은 두께 가중 평균이며, 액체 뒤의 캔버스는
  굴절 광선과 y=0 평면의 교점을 샘플링한다(별도 scene color 패스 불필요).
- **캔버스 자국**: 넓은 커널의 합에서 윤곽을 추출해 원판 무늬를 없앴다.
- **입자 크기**: 간격 0.03 → 0.02, 최대 262,144개. 분사량과 솔버 상수는 0.03 기준으로
  적고 코드가 환산하므로 `--spacing`을 바꿔도 물감의 양과 움직임이 비슷하게 유지된다.
- **솔버 메모리**: 셀 순서로 정렬한 위치 배열만 읽고, 이웃은 연속한 9줄로 순회한다.
  캔버스 stamp는 입자마다 8프레임에 한 번씩 나눠 찍는다.
- **물통(tub)**: 벽과 바닥이 정지한 액체처럼 밀도에 기여한다(닫힌 식). 벽은 양면이라
  넘친 물감은 바깥 면을 타고 흘러내린다.
- **재현성**: `--timestep fixed`는 프레임마다 같은 양을 진행한다. 이웃 합산 순서를 고정하고
  솔버 연산을 `precise`로 묶었다(드라이버가 실행 중 파이프라인을 다시 최적화하며 마지막
  비트를 바꾸기 때문). 같은 GPU에서 크라운을 두 번 돌리면
  화면 차이가 최대 1/255다. 다른 GPU나 드라이버와의 일치는 보장하지 않는다.
- 컴퓨트 셰이더의 공통 선언은 `pbf_common.glsl`, 색 혼합은 `mixing.glsl`에 있다. `Particle`이나 `ComputeUbo`를
  바꿀 때는 이 파일과 `paint_splatter.hpp`를 함께 고친다.

## 기록: 입자 경계의 지지직거림과 격자무늬 (2026-12-23)

**증상**: 방울과 왕관 벽의 가장자리에 세로줄과 네모난 조각이 보였다. 얇게 퍼진 물감에는
흰 격자가 비쳤다.

| 단계 | 바꾼 것 | 결과 |
|---|---|---|
| 1 | 깊이 블러의 허용폭 `fluidBlurDepthSigma` 0.1 → 0.03 | 네모난 덩어리는 줄었지만 줄무늬는 더 선명해짐. 줄이 모두 화면 축과 나란해서 블러 구조가 원인임을 확인 |
| 2 | 가로·세로로 나눈 블러를 원판 샘플링으로 교체 | 줄무늬가 사라지고 방울이 둥글어짐. 샘플이 성겨 방울에 점 잡음이 생김 |
| 3 | 두 번째 패스를 좁게(반경의 30%) | 점 잡음이 줄었지만 남음 |
| 4 | 두 번째 패스를 7×7 픽셀 전체로 | 점 잡음이 거의 사라짐 (현재 상태) |

**원인과 해결**

- *줄무늬*: 깊이 차이를 보는 블러는 가로와 세로로 나눌 수 없다. 나누면 방울 경계에서
  축 방향으로 값이 번진다. `fluid_blur.comp`는 이제 넓은 원판(48개)과 촘촘한 7×7(48개)을
  번갈아 쓴다. 샘플은 마주 보는 쌍으로만 더해 기울어진 면을 보존한다. 샘플 수가 반경과
  무관해져 최대 반경을 24px에서 64px로 늘렸다.
- *모양의 튐*: `surface.comp`가 이웃 수 기준으로 구와 타원체를 전환해, 이웃이 하나 드나들
  때마다 경계 입자의 모양이 바뀔 수 있었다. 커널 가중치 합에 따라 서서히 섞도록 바꿨다.
  2단계와 함께 넣어 단독 효과는 따로 재지 않았다.
- *격자무늬*: 한 겹 막의 불투명도가 계산상 약 23%여서 캔버스가 비쳤고, 두께 블러의 샘플
  간격(0.02)이 입자 간격과 비슷해 무늬가 지워지지 않았다. 불투명도 계수를 2 → 9로 올리고,
  블러 간격을 입자 크기에 비례시키고, 성긴 막의 입자는 옆으로 넓게 그린다.

**확인 (640×560 창, 338k 픽셀, 고친 뒤)**: 잔잔한 막에서 1/120초 간격 장면을 비교하면 16/255보다
크게 변한 픽셀은 5~8개다. 고치기 전 수치는 재지 않았고, 튀는 방울처럼 빠른 장면은 캡처로만
보았다. 블러 비용은 RTX 3070 Ti, 1280×720에서 0.06~0.35ms다.

## 기록: 크라운 스플래시 (2026-12-23)

`--preset crown --timestep fixed`, 막 깊이 0.06, 낙하 속도 3, 표면장력 0.2 기준.
방울은 약 1.2초에 나온다. `--viscosity`, `--surface-tension`, `--drop-speed`,
`--film-depth`, `--dry-rate`, `--pause-at`으로 재현한다.

| 조건 | 결과 |
|---|---|
| 점성 0.05 | 벽이 부서져 방울이 많이 튄다 |
| 점성 0.25 (기본값) | 왕관 벽, 가장자리 돌기, 떨어져 나온 방울 |
| 점성 0.5 | 방울 없이 매끈한 링 |
| 표면장력 0.2 → 1.5 | 차이가 작다 |
| 낙하 속도 5, 점성 0.05 | 벽이 바로 안개처럼 부서진다 |
| 마른 캔버스 (`--film-depth 0`) | 왕관이 생기지 않고 납작하게 퍼진다 |
| 마른 캔버스, 건조 0.15/s | 방사형으로 갈라진 자국 |
| 마른 캔버스, 건조 1.5/s | 둥근 얼룩. 점성이 낮을수록 가장자리가 거칠다 |

처음에는 왕관이 생기지 않았다. 무작위로 겹쳐 생성된 입자가 공중에서 방울을 찢었고, 솟을
젖은 막도 없었다. 방울을 같은 간격의 구 껍질로 채우고, 시작할 때 막을 까는 `filmDepth`를
추가해 해결했다.

## 기록: 색 섞임 (2026-12-23)

캔버스의 Kubelka-Munk(KM) 혼합과 팔레트는 이전부터 있었고 그대로 두었다. 어색했던 이유는
색이 **마른 자국에서만** 섞이고, 액체일 때는 입자마다 처음 색을 끝까지 유지했기 때문이다.

| 단계 | 이전 | 지금 | 효과 |
|---|---|---|---|
| 액체 안 (`pbf_finalize`) | 섞이지 않음 | 이웃의 색을 (이제 KM 단위로) 커널 가중 평균하고 `colorDiffusion`(1.5/s) 속도로 다가감 | 맞닿은 물감의 경계가 서서히 번짐 |
| 액체 표시 (`fluid_thickness`, `fluid_composite`) | 가장 앞 입자 하나의 색 | 시선 방향 두께로 가중 평균한 색을 블러해서 사용 | 입자별 원판 무늬가 사라지고 겹친 색이 이어짐 |
| 액체에서 캔버스로 (`deposit`) | 젖어 있는 동안 프레임마다 같은 양을 찍음 | 마르면서 잃은 만큼만 넘김. 입자 하나의 총량은 일정 | 섞이는 비율이 FPS와 건조 속도에 좌우되지 않음 |
| 캔버스 (`resolve`) | KM, 가장자리는 원판 자국의 합 | 같은 KM, 가중치 합에서 윤곽을 추출 | 색 계산은 같고 테두리가 매끈함 |

색 확산은 갱신 전의 색 사본(`pbf_velocity`가 저장)만 읽으므로 입자 처리 순서에 영향받지
않는다. 혼합은 평균 쪽으로만 가므로 새로운 색이 생기거나 발산하지 않는다.

액체 안의 혼합은 처음에 RGB 평균이어서 캔버스(KM)와 색이 달랐다. 2026-12-28에 고쳤다(아래).

## 기록: 마르기 전후의 색과 GPU 시간 (2026-12-28)

브랜치 `ex-paint-splatter-color-gpu`. 측정은 모두 Intel Iris Xe(내장 GPU), 1280×720, Release다.

### 스레드 분리는 효과가 없다

`multithreading` 예제처럼 스레드를 나누면 빨라질지 먼저 쟀다. 고치기 전, 창 모드의 평균이다.

| 프리셋 | 프레임 | GPU를 기다림 | CPU가 일함 |
|---|---|---|---|
| `default` | 46.0ms | 44.6ms | 1.4ms |
| `crown` | 64.1ms | 62.4ms | 1.7ms |
| `filled-box` | 186.9ms | 184.4ms | 2.5ms |

시뮬레이션이 이미 GPU에 있어서 CPU 일을 옮겨도 기다리는 시간은 그대로다. 그래서 스레드를
나누지 않고 GPU 일을 줄였다. GPU가 훨씬 빠르면 비율이 달라질 수 있다(재지 않음).

### GPU 일 줄이기

- **격자**: `grid_scatter`가 셀의 개수를 하나씩 줄이며 자리를 정한다. 끝나면 모두 0이라 다음
  substep에서 지울 필요가 없고, 복사본(`cellOffset`)도 없앴다. 블록 합은 `grid_count`가 함께
  세고, 빈 블록은 개수를 읽지 않는다.
- **바뀐 타일만 resolve**: `deposit`이 건드린 16×16 타일을 표시하고 `resolve`는 그 타일만 다시
  계산한다. `coverage`처럼 그림 전체가 바뀌는 값을 움직이면 모든 타일을 표시한다.
- **넓은 자국은 낮은 해상도로 누적**: 자국의 반경이 누적 텍셀 12개 이상으로 유지되는 한 1/2,
  1/4 해상도(`accScale`)에 더하고 `resolve`가 보간한다. 캔버스를 지울 때 정한다.

| 프리셋 | 고정 timestep, headless | 실시간, 창 (*) |
|---|---|---|
| `default` | 15.0 → 11.8ms | 46.1 → 30.6ms |
| `crown` | 53.7 → 26.9ms | 70.6 → 41.5ms |
| `filled-box` | 21.3 → 19.8ms | 159.5 → 100.4ms |

(*) 혼합 강도와 광택 전환을 넣기 전의 값이다. 그 둘은 고정 timestep의 `crown`에서 약 2.5ms를
더 쓴다. 실시간에서는 프레임이 빨라지면 substep 수도 줄어 차이가 더 커진다.

깊이 화면은 `crown`과 `filled-box`에서 이전과 최대 1/255만 다르다. `default`는 이 GPU에서 고치기
전 코드도 실행할 때마다 약 6초 뒤부터 입자 몇 개가 조금씩 달라진다.

### 색이 달라지던 원인

| 원인 | 고친 것 | 결과 |
|---|---|---|
| 누적할 때 소수점을 버려서, 밝은 채널의 작은 K/S가 1/3쯤 사라짐 (버그) | 나머지를 확률로 삼아 올림(`ditherRound`) | 파랑 0.90이 0.94로 마르던 것이 0.90으로 마름 |
| 액체는 RGB 평균, 캔버스는 KM | 확산, 두께 평균, 누적이 모두 `mixing.glsl`을 씀 | 섞인 색이 말라도 유지됨 |
| 방울 뒤의 물감까지 색 평균에 들어감 | 앞 표면에서 멀수록 가중치를 줄임(`kPaintHidingDepth`) | 노란 방울이 파란 웅덩이 앞에서도 노랑 |
| 광택과 음영이 마지막 순간에 한꺼번에 사라짐 | 젖은 정도에 따라 무광의 평평한 색으로 이어짐 | 빨강이 0.83 → 0.90으로 약 1초에 걸쳐 변함 |
| `paint set rate`: 마른 층이 8비트라 작은 변화가 반올림으로 사라짐 (버그) | 마른 층에도 디더링 | 오래된 선이 옅어지지 않음 |

### 섞으면 탁해지는 이유와 `pigment strength`

KM에서는 가장 많이 흡수하는 안료가 결과를 좌우한다. 보색에 가까운 물감을 섞으면 세 채널을 모두
흡수해서 어두운 회갈색이 된다. 실제 물감도 그렇지만, 파장을 RGB 세 개로만 나눠 계산해서 더
심해진다. 그래서 (K/S)^strength를 평균하게 하고 `strength`를 조절값으로 내놓았다. 섞이지 않은
색은 어느 값에서도 그대로다.

| 1:1로 섞은 색 (계산값) | 1.0 (원래 KM) | 0.5 (기본값) | RGB 평균 |
|---|---|---|---|
| 빨강 + 파랑 | (0.36, 0.34, 0.36) | (0.46, 0.37, 0.46) | (0.57, 0.40, 0.57) |
| 파랑 + 노랑 | (0.36, 0.64, 0.30) | (0.47, 0.66, 0.41) | (0.60, 0.68, 0.55) |

UI는 Canvas and tub의 `pigment strength`, 명령줄은 `--mix-strength 0.2~1`이다. 누적값의 단위가
달라지므로 바꾸면 캔버스를 지운다. 이전의 `mix vividness`는 `darkest pigment`로 이름을 바꿨다.
원색의 가장 어두운 채널(0.2~0.25)보다 낮은 하한(0.12)이라 기본 팔레트에서는 효과가 없다.

### 웹과 NVIDIA에서 확인 (RTX 3070 Ti)

- **웹 빌드**: `resolve.comp`가 WGSL로 변환되지 않았다. WebGPU는 호출마다 다르게 `return`할 수
  있는 분기 뒤의 `barrier()`를 허용하지 않는다. `barrier()`를 `PASS` 분기 앞으로 옮겨 고쳤다.
- **화면**: 프리셋 7개를 데스크톱과 웹에서 200프레임씩(960×540, 고정 timestep) 실행했다. 양쪽 모두
  오류가 없고, 16/255보다 크게 다른 픽셀은 `filled-box`와 `overflow` 3%, 나머지 0.4% 이하다.
  웹의 최소 기능 모드(`--features 0`)는 `default`, `crown`, `filled-box`만 확인했고 차이가 없다.
- **`paint set rate` 1**: `default`와 `crown`에서 데스크톱과 웹의 차이가 위와 같은 수준이다.
- **속도**: 프레임 시간(ms). 1280×720, Release, headless, 고정 timestep, 480프레임씩 세 번의 중앙값.

| 프리셋 | 변경 전 (`78ec487`) | 변경 후 (`07f9a0d`) | 투명도와 농도까지 |
|---|---|---|---|
| `default` | 2.63 | 2.14 | 2.16 |
| `crown` | 11.08 | 2.07 | 2.07 |
| `filled-box` | 2.40 | 2.04 | 1.96 |

`crown`은 캔버스가 10.9 → 0.4ms로 줄어든 효과다. 아래 "GPU 시간" 표는 이 변경 전의 값이다.

## 투명도 (2026-12-28)

`--transparency 0~1`, UI는 Canvas and tub의 `transparency`. 0은 이전과 같은 불투명한 물감, 1은 옅게
물들기만 하는 물감이다. 장면 전체에 하나이고, 값 하나로 세 곳을 함께 바꾼다.

| 곳 | 0 | 투명해지면 |
|---|---|---|
| 캔버스 (`resolve`) | `coverage` | `coverage` × e^(-3.5 × 투명도) |
| 액체의 불투명도 (`fluid_composite`) | 두께에 상수를 곱함 | 같은 양이 캔버스에 남길 농도로 맞춤 |
| 뒤의 물감 가리기 (`fluid_thickness`) | `kPaintHidingDepth` | 같은 비율로 줄어 뒤의 색도 섞임 |

투명한 액체는 뒤를 덮지 않고 색유리처럼 거른다(`behind * mix(1, base, opacity)`). 흰 종이 위에서는
캔버스의 식과 같다. 표면의 광택은 투명해도 남는다.

처음에는 마르는 순간 색이 확 옅어졌다. 액체의 농도를 캔버스와 같은 단위로 바꾸면서 고친 것:

- 자국의 반경에는 48텍셀 상한이 있다. 작은 캔버스(`crown`)에서는 `depositRadius`보다 좁다.
- 그리는 타원체는 서로 겹쳐, 두께의 합이 실제의 2.4배다.
- 비스듬히 보면 막이 두껍게 재진다. 법선 방향의 두께를 쓴다.
- 마르는 동안 이미 캔버스로 넘어간 양을 액체에서 뺀다.

`crown`의 노란 막(깊이 0.06, 건조 2/s) 가운데의 파란 채널:

| 투명도 | 마르기 직전, 고치기 전 | 마르기 직전, 지금 | 마른 뒤 |
|---|---|---|---|
| 0.4 | 53 | 131 | 144 |
| 0.7 | 106 | 209 | 207 |
| 1 | 172 | 238 | 237 |

투명도 0의 화면은 이전과 최대 1/255만 다르다. 웹은 투명도 0.7의 `default`와 `crown`(`--features 0`)에서
데스크톱과 0.3% 이하의 픽셀만 다르다.

한계: 겹쳐 칠한 순서는 저장하지 않으므로, 마른 뒤 겹친 곳은 거른 색이 아니라 섞인 색이다.

## 농도 (2026-12-28)

`--concentration 0~1`, UI는 스포이드의 `concentration`. 값을 여러 개 주면 스포이드 순서대로 쓴다
(`--concentration 1 0.1`). 물이나 기름에 섞인 안료의 양이고, 1은 이전과 같다. 이전에는 캔버스에
남기는 양에만 쓰여서, 묽은 물감도 액체일 때는 진하게 보였다.

- **섞이는 비율**: 액체 안의 확산(`pbf_finalize`)과 화면의 색 평균(`fluid_thickness`)을 액체가 아니라
  안료의 양으로 가중한다. 농도도 같은 속도로 퍼진다. 이웃의 농도는 풀이가 끝나 비어 있는 λ 자리
  (`sx.w`)로 전달하므로 버퍼가 늘지 않는다.
- **불투명도**: 안료의 두께로 계산한다. 묽을수록 투명한 물감의 식으로 넘어가 마를 때 색이 이어진다.
  광택과 물 모드의 반사는 액체의 두께를 따른다. 그래서 앞 표면의 농도를 `fluidColor.r`에 저장한다.
- **마른 자국의 윤곽**: 누적값은 안료의 양이라, 묽은 선은 윤곽의 기준보다 낮아 끊긴다. 기준을 가장 묽은
  스포이드의 농도에 맞춘다(`outlineAt`). 진한 물감을 함께 쓰면 그 가장자리가 조금 넓어진다.

농도 1의 화면은 이전과 최대 1/255만 다르다(`default`, `crown`, `filled-box`).

투명도와의 차이: 투명도는 안료의 성질이라 두껍게 부어도 비치고, 섞이는 힘은 그대로다. 농도는 안료의
양이라 섞일 때도 약하다. 젖은 막(`filmDepth`)의 농도는 항상 1이다.

## TODO: 물감의 종류

수채, 유화처럼 종류를 고르고 투명도, 농도, 채도, 명도를 조절하고 싶다. 투명도와 농도는 구현했고(위),
아래는 개념을 다듬은 초안이다.

네 값은 층위가 다르다. 투명도와 농도는 **물감의 성질**이고, 채도와 명도는 **안료의 색**이면서
섞고 겹친 **결과**이기도 하다.

| 조절값 | 뜻 | 지금 있는 것 | 필요한 것 |
|---|---|---|---|
| 투명도 (은폐력) | 밑의 종이와 색이 비치는 정도. 산란 S가 작을수록 투명 | `transparency`가 `coverage`, `kPaintHidingDepth`, 액체의 불투명도를 함께 조절 | K와 S를 따로 저장 (K/S 비율만으로는 얇은 층을 정확히 표현할 수 없음) |
| 농도 | 물이나 기름에 섞인 안료의 양. 묽으면 옅고 잘 비침 | `concentration`이 캔버스에 남는 양, 액체의 불투명도, 섞이는 비율을 조절 | 물이 마르는 속도와 점성에도 반영 |
| 채도 | 안료 색의 선명함 | 스포이드 색, `pigment strength` (섞인 색만) | 스포이드 색을 HSV나 OKLCH로 고르는 UI |
| 명도 | 안료 색의 밝기. 흰 물감을 섞은 것과 물로 묽힌 것은 다름 | 스포이드 색 | 위와 같음. 흰 안료 추가 |

종류는 위의 값과 이미 있는 값을 묶은 프리셋으로 만든다. 정도는 출발점이고, 눈으로 맞춰야 한다.

| 종류 | 투명도 | 농도 | 점성 | 광택 | 마름 | 더 필요한 효과 |
|---|---|---|---|---|---|---|
| 수채 | 높음 | 낮음 | 낮음 | 마르면 없음 | 빠름 | 종이에 번짐, 가장자리에 안료가 몰림 |
| 과슈 | 낮음 | 높음 | 중간 | 없음 | 빠름 | |
| 아크릴 | 중간 | 중간 | 중간 | 약간 | 빠름 | 마르면 조금 어두워짐 |
| 유화 | 안료마다 다름 | 높음 | 높음 | 남음 | 아주 느림 | 붓과 물감의 두께(임파스토) |
| 잉크 | 높음 | 높음 | 아주 낮음 | 없음 | 빠름 | 종이에 번짐 |

순서:

- [x] 투명도 하나로 액체와 캔버스를 함께 조절 (스포이드마다가 아니라 장면 전체)
- [x] `concentration`을 액체의 색과 불투명도에 반영
- [ ] 스포이드 색의 채도, 명도 UI
- [ ] 종류 프리셋(`--paint watercolor|gouache|acrylic|oil|ink`)
- [ ] K와 S를 따로 누적해 종이 위의 얇은 층을 KM 식으로 계산 (겹쳐 칠한 수채)
- [ ] 두께를 캔버스에 남겨 마른 뒤에도 음영과 광택 표현 (유화)
- [ ] 종이의 흡수, 번짐, 가장자리에 몰리는 안료 (수채)

종류는 우선 장면 전체에 하나로 한다. 스포이드마다 다르게 하려면 입자가 종류를 들고 다녀야 하고(지금 96바이트에
남는 자리가 없다), 서로 다른 종류가 섞일 때의 규칙도 필요하다.

## GPU 시간 (RTX 3070 Ti, 1280×720, 창 하나, ms, 2026-12-28 변경 전)

짧게 실행한 뒤의 한 표본이라 대략의 크기만 보여 준다.

| 프리셋 | substep 1회 | 캔버스 | 입자 그리기 | 블러 |
|---|---|---|---|---|
| `default` | 0.9 | 0.3 | 0.03 | 0.06 |
| `filled-box` (채우는 중) | 2.8 | 0.1 | 1.0 | 0.35 |
| `crown` | 3.9 | 3.7 | 0.25 | 0.30 |

## 프리셋과 실행 옵션

| `--preset` | 내용 |
|---|---|
| `default` | 두 색 줄기를 흘리는 진자 |
| `ribbon` | 옅은 띠 세 개가 겹치는 원뿔 진자 |
| `rosette` | 가는 선 하나로 그리는 꽃 모양 |
| `lissajous` | Blackburn 진자의 리사주 곡선 |
| `filled-box` | 가득 차면 멈추는 마르지 않는 물통 |
| `overflow` | 계속 부어 넘치는 물통 |
| `crown` | 얇은 젖은 막에 떨어지는 방울 |

| 옵션 | 설명 |
|---|---|
| `--timestep realtime\|fixed`, `--time-scale` | 시간 진행 방식, 배속 |
| `--pause-at <초>`, `--hide-ui` | 지정한 시뮬레이션 시각에 정지, 패널 숨김 (비교 캡처용) |
| `--viscosity`, `--surface-tension`, `--floor-friction`, `--dry-rate`, `--film-depth`, `--drop-speed` | 프리셋 값 덮어쓰기. 프리셋을 바꿔도 유지 |
| `--spacing`, `--canvas-res` | 입자 간격, 캔버스 해상도 |
| `--view paint\|water\|particles\|density\|depth\|normals` | 액체를 그리는 중간 단계 보기. 깊이의 줄은 0.05마다 하나 |
| `--smoothing` | 액체 표면을 흐리는 반경 (월드 단위, 0이면 거의 흐리지 않음) |
| `--mix additive\|subtractive\|kubelka-munk` | 액체와 캔버스에서 색을 섞는 방법 |
| `--transparency` | 물감의 투명도. 0은 밑을 가리고, 1은 옅게 물들인다 (기본 0) |
| `--concentration` | 안료의 농도, 스포이드마다 하나씩. 마지막 값을 나머지에 쓴다 (기본 1) |
| `--mix-strength` | kubelka-munk에서 섞인 색의 탁함. 1은 실제 물감처럼 탁하고, 낮을수록 선명 (기본 0.5) |

## UI 패널

자주 쓰는 버튼과 배속을 맨 위에 두고 나머지는 용도별로 묶었다. `Reset values`는 현재
프리셋의 처음 값으로 되돌린다.

| 묶음 | 내용 |
|---|---|
| (맨 위) | 프리셋, Restart, Reset values, Clear canvas, Top view, Save PNG, Pause/Step, 배속 |
| Paint | 점성, 표면장력, 응집, 바닥 마찰, 건조, 색 확산, 중력 |
| Pouring | 연속 줄기 또는 방울, 분사량, 키보드/진자 제어 |
| Spoids / Pendulum | 스포이드별 구멍·속도·색·회전, 진자의 길이·초기 조건 |
| Canvas and tub | 벽, 월드 배율, 젖은 막, 자국, 색 혼합 모델 |
| Look | 물/물감 전환, 광택, 조명, 스무딩, 표시 여부 |
| Solver and debug | timestep, substep, 반복 수, 디버그 렌더, GPU 시간 |

제거한 것: 호출되지 않던 `seedParticles`와 seed jitter, XPBD compliance 전환, 정육면체
방울 생성. 프리셋마다 바꿀 일이 없는 값(dp/vel clamp, scorr, solver relax, 블러 반복 수와
최대 반경, deposit height 등)은 코드 기본값만 남겼다.

## 참고 문헌

- Macklin, Müller. *Position Based Fluids.* ACM TOG 32(4), 2013.
- Müller et al. *Position Based Dynamics.* 2007.
- Macklin et al. *Small Steps in Physics Simulation.* SCA 2019 (substep > iteration).
- Yu, Turk. *Reconstructing Surfaces of Particle-Based Fluids Using Anisotropic Kernels.* ACM TOG 2013.
- Akinci et al. *Versatile Surface Tension and Adhesion for SPH Fluids.* ACM TOG 2013.
- 프로젝트 선례: `particle`(컴퓨트 멀티 파이프라인+동기화), `pbd`(공간 해시), `soap_bubble`(오프스크린 캡처).
