# Path Tracer

## 개요

광선으로 그리는 렌더러를 맨 처음부터 쌓아 올린다. 픽셀마다 광선 하나를 쏘는 것에서 시작해, 빛이 실제로 다니는 길을 따라가는 오프라인 렌더러로 끝난다. Vulkan의 하드웨어 레이 트레이싱(`VK_KHR_ray_tracing_pipeline`)을 쓰므로 이를 지원하는 GPU가 필요하다.

```
.\dev run path_tracer -Config Release --step 5
```

| `--step` | 질문 | 새로 나오는 것 |
| --- | --- | --- |
| 1 | 이 픽셀에 무엇이 보이나? | 가속 구조, SBT, hit/miss shader |
| 2 | 그 점에서 광원이 보이나? | 그림자 광선 |
| 3 | 거울과 유리 너머에는? | Whitted 레이 트레이싱, 프레넬, 굴절 |
| 4 | 다른 곳에서 튕겨 온 빛은? | path tracing, 몬테카를로 |
| 5 | 왜 이렇게 지글거리나? | 중요도 샘플링, 광원 샘플링, MIS, 러시안 룰렛 |
| 6 | 거친 금속과 하늘은? | GGX, HDR 환경맵 샘플링 |
| 7 | 사진처럼 만들려면? | 텍스처, 렌즈와 초점, 샘플 누적, 파일 저장 |

- 장면: `--scene cornell|spheres|models|lights`
- 왼쪽 클릭: 그 픽셀에서 나간 광선의 경로를 선으로 그린다. 카메라를 돌려 옆에서 볼 수 있다. 오른쪽 클릭: 그곳에 초점을 맞춘다
- 1단계의 `--view 0..4`: 색, 법선, 거리, 물체, 삼각형 안의 위치

## 오프라인 렌더링

```
path_tracer --headless --step 7 --width 1920 --height 1080 --samples 4096 --samples-per-frame 8 --output out/models
```

목표 샘플 수를 채우면 `out/models.png`(톤 매핑한 그림)와 `out/models.hdr`(실제 밝기 값)를 쓰고 끝난다. 방법을 비교하는 옵션은 `--strategy 0|1|2`(우연히, 광원을 골라서, 둘 다), `--importance`, `--roulette`, `--bounces`, `--seed`, `--aperture`, `--focus`, `--exposure`, `--sky`다.

경로를 옆에서 본 그림도 창 없이 만들 수 있다.

```
path_tracer --headless --step 5 --show-paths 480 540 --move-camera 3.4 -2.0 -3.2 0 -0.9 -0.4 --width 960 --height 600 --frames 256 --screenshot paths.png
```

## 구조

```
raygen.rgen   픽셀마다 한 번. 카메라 광선을 만들고 네 가지 방법 중 하나로 빛을 구한다
  ├─ traceRayEXT ─► closest.rchit  가장 가까운 삼각형의 위치, 법선, 재질을 돌려준다
  │              └► nothing.rmiss  아무것도 맞지 않았다
  └─ 그림자 광선 ──► shadow.rmiss   광원까지 막힌 것이 없다
display.frag  누적한 합을 샘플 수로 나누고 노출, 톤 매핑, 감마를 적용한다
```

| 파일 | 내용 |
| --- | --- |
| `base/vge_acceleration_structure` | BLAS(메시의 삼각형 트리)와 TLAS(물체의 트리)를 만든다 |
| `scene` | 장면 네 개, 재질과 광원, shader가 읽는 버퍼 |
| `environment` | HDR 하늘과, 밝은 곳을 자주 고르기 위한 누적 분포 표 |
| `path_tracer` | 파이프라인, SBT, 누적, 경로 표시, 저장 |
| `bsdf.glsl`, `lights.glsl` | 방향과 광원을 고르는 함수와 그 확률 밀도 |

hit shader는 표면을 설명하기만 하고 새 광선을 쏘지 않는다. 튕김은 raygen의 반복문이다. 재귀 깊이가 1이면 되고, 알고리즘 전체를 한 파일에서 위에서 아래로 읽을 수 있다.

## 맞는지 확인하는 방법

4단계와 5단계의 모든 방법은 노이즈만 다르고 **평균은 같아야 한다**. 코넬 박스를 480×300, 8192샘플로 렌더해 HDR 평균을 비교하면 방법 사이의 차이가 0.02% 이내다. 하늘이 있는 장면을 튕김만으로 렌더하면 작고 밝은 해를 거의 만나지 못해 같은 샘플 수에서도 노이즈가 훨씬 크다.

이 비교는 샘플링과 확률 밀도의 실수를 찾아낸다. 재질 식 자체가 틀리면 모든 방법이 똑같이 틀리므로 찾지 못한다.

## 한계

- 거친 금속은 GGX의 단일 산란만 계산해서, 거칠수록 실제보다 조금 어둡다.
- 유리는 매끈한 것만 있고, 그림자 광선은 유리를 통과하지 못한다. 유리 아래의 밝은 무늬(caustic)는 튕긴 광선이 우연히 광원에 닿을 때만 생겨서 노이즈가 많다.
- 노이즈 제거기는 없다. 튀는 점은 "limit brightness"로 누를 수 있지만 평균이 어두워진다.

## 참고

- Shirley, [*Ray Tracing in One Weekend*](https://raytracing.github.io) — 같은 내용을 CPU에서 처음부터
- Pharr, Jakob, Humphreys, [*Physically Based Rendering*](https://pbr-book.org)
- Whitted, *An Improved Illumination Model for Shaded Display* (1980)
- Kajiya, *The Rendering Equation* (1986)
- Veach, *Robust Monte Carlo Methods for Light Transport Simulation* (1997)
- Heitz, *Sampling the GGX Distribution of Visible Normals* (2018)
- [NVIDIA Vulkan Ray Tracing Tutorial](https://nvpro-samples.github.io/vk_raytracing_tutorial_KHR/)
