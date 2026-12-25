# Path Tracer

## 개요

광선으로 그리는 렌더러를 맨 처음부터 쌓아 올린다. 픽셀마다 광선 하나를 쏘는 것에서 시작해, 빛이 실제로 다니는 길을 따라가는 오프라인 렌더러를 만들고, 같은 것을 실시간으로 바꾼다. Vulkan의 하드웨어 레이 트레이싱(`VK_KHR_ray_tracing_pipeline`)을 쓰므로 이를 지원하는 GPU가 필요하다.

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
| 8 | 움직이면서 보려면? | 픽셀마다 경로 하나, 재투영, 이웃 평균(SVGF), TAA |

- 장면: `--scene cornell|spheres|models|lights|glass|furnace`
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

## 실시간 렌더링 (8단계)

```
path_tracer --step 8 --orbit 20
```

프레임마다 픽셀당 경로 하나만 추적하고, 모자란 표본을 앞 프레임과 이웃 픽셀에서 가져온다. 창의 왼쪽은 실시간 결과, 오른쪽은 같은 표본의 단순 평균이다. 카메라가 멈춰 있으면 오른쪽이 오프라인 결과로 수렴한다.

```
raygen         빛 ÷ 표면 색, 표면 색, 직접 보이는 빛, 표면 정보(법선·거리·물체)를 따로 쓴다
temporal.comp  같은 점을 앞 프레임에서 찾아 평균에 더한다. 밝기의 분산도 구한다
filter.comp    같은 표면의 이웃과 평균 낸다. 간격을 두 배씩 넓혀 다섯 번
resolve.comp   표면 색을 다시 곱하고, 프레임마다 다른 위치에서 본 것을 평균 내 경계를 다듬는다
```

`--show 0..8`로 중간 그림을, `--history`, `--iterations`, `--smooth-edges`로 각 단계를 끈 결과를 볼 수 있다. `--orbit`은 카메라를 돌린다.

960×540에서 표본 4096개의 평균을 기준으로 잰 PSNR(dB, 클수록 가깝다). 움직임은 초당 30도다.

| 장면 | 입력 | 시간 평균 | + 이웃 평균 | + TAA | 멈춘 카메라 | 단순 평균 16개 | 64개 | 256개 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| models | 12.5 | 23.6 | 27.3 | **28.6** | 33.2 | 25.6 | 31.1 | 34.8 |
| cornell | 17.8 | 29.2 | 32.2 | **34.6** | 38.4 | 26.6 | 30.5 | 35.1 |
| spheres | 11.7 | 20.7 | 27.1 | **28.4** | 35.0 | 24.6 | 30.4 | 35.1 |

GPU 시간(RTX 3070 Ti, Release, 세 번 잰 중앙값, ms):

| 장면 | 해상도 | 광선 | 시간 평균 | 이웃 평균 | TAA | 합 |
| --- | --- | --- | --- | --- | --- | --- |
| models | 1280×720 | 3.9 | 0.5 | 2.7 | 0.2 | 7.3 |
| cornell | 1280×720 | 2.9 | 0.3 | 2.1 | 0.4 | 5.7 |
| spheres | 1280×720 | 4.4 | 0.3 | 2.7 | 0.4 | 7.8 |
| models | 1920×1080 | 8.5 | 0.7 | 5.7 | 0.7 | 15.6 |
| cornell | 1920×1080 | 6.4 | 0.7 | 4.6 | 0.8 | 12.5 |
| spheres | 1920×1080 | 9.5 | 0.7 | 6.1 | 0.9 | 17.2 |

노이즈를 지우는 비용은 표본 하나를 더 쏘는 비용과 비슷한데, 표본 하나를 더 쏘면 노이즈는 √2배만 줄어든다.

만들면서 PSNR로 찾은 문제 두 가지:

- 유리 너머의 상과 매끈한 반사는 표면과 다르게 움직인다. 앞 프레임을 그대로 믿으면 낡은 상이 남는다. 카메라가 움직이는 동안 유리 너머는 이력을 쓰지 않고, 매끈한 표면은 4프레임까지만 쓴다. 뒤의 수정과 합쳐 models가 26.4에서 28.6 dB가 됐다.
- 원래 SVGF처럼 첫 번째 이웃 평균을 항상 이력에 넣으면 그림자 경계가 프레임마다 더 번진다. 이력이 8프레임보다 짧을 때만 넣는다. 멈춘 models가 30.5에서 33.2 dB가 됐다.

## 재질과 빛의 보완

7단계까지는 꺼져 있고 8단계에서 켜진다. 옵션으로 어느 단계에서나 바꿀 수 있다.

- `--energy 1`: GGX는 미세면에서 한 번 튕긴 빛만 세므로 거친 금속이 어둡다. 잃는 비율을 표로 구해 돌려준다(Turquin 2019). `--scene furnace`는 흰 물체를 흰 빛 안에 둔 시험이다. 켜면 금속 공이 거의 사라진다.
- `--clear-shadows 1`: 그림자 광선이 유리를 통과한다. 유리 아래의 밝은 무늬(caustic)와 거기서 나오는 튀는 점이 없어지는 대신, 결과가 참값과 달라진다. 표본 4096개로도 두 그림의 PSNR은 models 29.3, cornell 28.9, spheres 23.2 dB다.
- `--limit N`: 표본 하나의 밝기를 제한한다. 8단계의 노이즈 제거에만 들어가고 단순 평균에는 영향을 주지 않는다.
- 거친 유리: 재질의 거칠기가 0.03 이상이면 미세면 모델로 굴절한다(Walter 2007). `--scene glass`에서 볼 수 있다.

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
| `realtime` | 8단계의 그림들과 노이즈를 지우는 세 pass |
| `path_tracer` | 파이프라인, SBT, 누적, 경로 표시, 저장 |
| `bsdf.glsl`, `lights.glsl` | 방향과 광원을 고르는 함수와 그 확률 밀도 |

hit shader는 표면을 설명하기만 하고 새 광선을 쏘지 않는다. 튕김은 raygen의 반복문이다. 재귀 깊이가 1이면 되고, 알고리즘 전체를 한 파일에서 위에서 아래로 읽을 수 있다.

## 맞는지 확인하는 방법

4단계와 5단계의 모든 방법은 노이즈만 다르고 **평균은 같아야 한다**. 코넬 박스를 480×300, 8192샘플로 렌더해 HDR 평균을 비교하면 방법 사이의 차이가 0.02% 이내다. 하늘이 있는 장면을 튕김만으로 렌더하면 작고 밝은 해를 거의 만나지 못해 같은 샘플 수에서도 노이즈가 훨씬 크다.

이 비교는 샘플링과 확률 밀도의 실수를 찾아낸다. 재질 식 자체가 틀리면 모든 방법이 똑같이 틀리므로 찾지 못한다.

## 한계

브라우저에서는 돌지 않는다. WebGPU에 가속 구조와 광선이 없다 ([10_web.md](10_web.md#what-cannot-run-in-a-browser)).

- 거친 유리도 여러 번 튕긴 빛을 잃어서 어둡고, 금속과 달리 돌려주지 않는다. 광원을 골라 찾지도 못해서 노이즈가 많다.
- `--clear-shadows`를 끄면 유리 아래의 밝은 무늬(caustic)는 튕긴 광선이 우연히 광원에 닿을 때만 생겨서 노이즈가 많다.
- 실시간에서 움직이는 것은 카메라뿐이다. 물체가 움직이면 앞 프레임의 위치를 물체마다 알아야 한다.
- 실시간에서 움직이는 동안 유리 너머에는 노이즈가 남고, 빛과 반사를 한 그림으로 평균 내서 매끈한 플라스틱의 반사가 조금 흐려진다.

## 참고

- Shirley, [*Ray Tracing in One Weekend*](https://raytracing.github.io) — 같은 내용을 CPU에서 처음부터
- Pharr, Jakob, Humphreys, [*Physically Based Rendering*](https://pbr-book.org)
- Whitted, *An Improved Illumination Model for Shaded Display* (1980)
- Kajiya, *The Rendering Equation* (1986)
- Veach, *Robust Monte Carlo Methods for Light Transport Simulation* (1997)
- Heitz, *Sampling the GGX Distribution of Visible Normals* (2018)
- Schied et al., *Spatiotemporal Variance-Guided Filtering* (2017)
- Karis, *High Quality Temporal Supersampling* (2014)
- Turquin, *Practical multiple scattering compensation for microfacet models* (2019)
- Walter et al., *Microfacet Models for Refraction through Rough Surfaces* (2007)
- [NVIDIA Vulkan Ray Tracing Tutorial](https://nvpro-samples.github.io/vk_raytracing_tutorial_KHR/)
