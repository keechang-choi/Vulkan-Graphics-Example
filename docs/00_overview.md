# Vulkan Graphics Example — 예제 목록 및 개요

Vulkan API를 사용해 컴퓨터 그래픽스의 다양한 기법을 구현한 예제 모음.  
C++ (Vulkan-hpp RAII), CMake, MinGW-w64 환경에서 개발되었으며 Windows 기준으로 테스트됨.

## 예제 목록

| # | 예제 | 주요 기법 | 문서 |
|---|------|-----------|------|
| 1 | [triangle](../src/examples/triangle) | Vertex/Index Buffer, 기본 파이프라인 | [01_triangle.md](01_triangle.md) |
| 2 | [pipelines](../src/examples/pipelines) | 다중 파이프라인, glTF 로딩, Phong/Toon/Wireframe | [02_pipelines.md](02_pipelines.md) |
| 3 | [animation](../src/examples/animation) | 스켈레탈 애니메이션, 스키닝, Dynamic UBO | [03_animation.md](03_animation.md) |
| 4 | [particle](../src/examples/particle) | Compute Shader, N-body, GPU 스키닝, RK4 적분 | [04_particle.md](04_particle.md) |
| 5 | [pbd](../src/examples/pbd) | CPU PBD, Soft Body, Spatial Hash, 다중 시나리오 | [05_pbd.md](05_pbd.md) |
| 6 | [cloth](../src/examples/cloth) | GPU PBD Cloth, Jacobi/Gauss-Seidel, Geometry Shader | [06_cloth.md](06_cloth.md) |
| 7 | [deferred](../src/examples/deferred) | Deferred Shading, G-Buffer MRT, 다중 조명 | [07_deferred.md](07_deferred.md) |
| 8 | [pbr](../src/examples/pbr) | Deferred PBR, IBL(irradiance/prefilter/BRDF LUT) | [08_pbr_bugfixes.md](08_pbr_bugfixes.md), [ibl_theory.md](ibl_theory.md) |
| 9 | [soap_bubble](../src/examples/soap_bubble) | 박막 간섭, SSR, 오프스크린 배경 캡처 | — |
| 10 | [paint_splatter](../src/examples/paint_splatter) | GPU PBF 유체, 스크린 스페이스 액체 렌더링, 물감 퇴적/건조, 진자 분사, 크라운 | [09_paint_splatter.md](09_paint_splatter.md) |
| 11 | [multithreading](../src/examples/multithreading) | 여러 스레드의 커맨드 기록, 시뮬레이션·렌더 스레드 분리 | [11_multithreading.md](11_multithreading.md) |
| 12 | [fur](../src/examples/fur) | Shell, GPU 시뮬레이션 strand, Kajiya-Kay/Marschner | [12_fur.md](12_fur.md) |
| 13 | [path_tracer](../src/examples/path_tracer) | 하드웨어 레이 트레이싱, Whitted, path tracing, MIS, HDR 저장, 그리면서 배우는 간접광 캐시 | [13_path_tracer.md](13_path_tracer.md) |
| 14 | [portals](../src/examples/portals) | 스텐실 거울·유리창·포탈, 재귀, 광선과 비교 | [14_portals.md](14_portals.md) |
| 15 | [oit](../src/examples/oit) | 순서에 상관없는 투명 여덟 가지: peeling, linked list, weighted, moments, stochastic, 광선 | [15_oit.md](15_oit.md) |
| 16 | [antialiasing](../src/examples/antialiasing) | SSAA, MSAA, 알파 투 커버리지, FXAA, SMAA 방식, TAA, 셰이더 거르기의 결과와 비용 비교 | [16_antialiasing.md](16_antialiasing.md) |
| 17 | [neural_image](../src/examples/neural_image) | 이미지 한 장을 신경망, 특징 격자, 2D 가우시안으로 학습하기. Slang 자동 미분 | [17_neural_image.md](17_neural_image.md) |
| 18 | [gaussian_splatting](../src/examples/gaussian_splatting) | 3D 가우시안 뷰어. 투영, GPU 기수 정렬, 구면 조화, 정렬 없는 확률적 방법 | [18_gaussian_splatting.md](18_gaussian_splatting.md) |
| 19 | [radiance_fields](../src/examples/radiance_fields) | 사진에서 3D 장면 배우기. NeRF, 해시 격자, 3D 가우시안(미분 가능한 래스터라이저) | [19_radiance_fields.md](19_radiance_fields.md) |
| 20 | [inverse_rendering](../src/examples/inverse_rendering) | 그림에서 재질, 빛, 모양 찾기. 가장자리의 미분, 구면 가우시안, 거리 함수 | [20_inverse_rendering.md](20_inverse_rendering.md) |
| 22 | [sky](../src/examples/sky) | 볼류메트릭 구름, 대기 산란, Mie 이론, 무리와 무지개, 변하는 날씨와 태양 | [22_sky.md](22_sky.md) |

11~20은 `--step N`으로 한 단계씩 따라가는 학습용 예제다. 11, 13, 17, 19, 20은 데스크탑에서만 빌드된다. 이유는 [10_web.md](10_web.md#what-cannot-run-in-a-browser)에 있다.

## 공통 기반 구조 (`src/base/`)

모든 예제는 `VgeBase`를 상속하며 아래 공통 유틸리티를 사용한다:

| 모듈 | 역할 |
|------|------|
| `vge_base` | Vulkan 초기화, 스왑체인, 렌더루프 |
| `vgeu_buffer` | VMA 기반 버퍼 추상화 |
| `vgeu_gltf` | glTF 2.0 모델 로딩 (스키닝 포함) |
| `vgeu_texture` | 텍스처 로딩 |
| `vgeu_ibl` | IBL 맵 생성 (irradiance, prefilter, BRDF LUT) |
| `vgeu_camera` | 카메라 (Arcball / FPS) |
| `vgeu_ui_overlay` | ImGui 기반 디버그 UI |
| `vgeu_build` | descriptor, 파이프라인, 버퍼, barrier를 짧게 만드는 함수 |
| `vge_shapes` | 상자, 공, 매듭, 여우, 털 같은 모양을 버퍼 하나에 (portals, oit, antialiasing) |
| `vgeu_compare` | GPU 시간, 셰이더 실행 횟수, 두 그림의 비교와 오차 |
| `vge_acceleration_structure` | 레이 트레이싱의 BLAS/TLAS (데스크탑) |
| `vgeu_utils` | 공통 유틸리티 |

## 예제 복잡도 흐름

```
triangle
  └─► pipelines (glTF + 다중 파이프라인)
        └─► animation (스키닝 + Dynamic UBO)
              ├─► particle (Compute + GPU 스키닝)
              ├─► pbd (CPU 물리 + 다중 시뮬레이션)
              ├─► cloth (GPU PBD + Geometry Shader)
              ├─► paint_splatter (GPU PBF 유체 + 물감 퇴적)
              └─► fur (shell + strand 시뮬레이션)

deferred (독립적 렌더링 기법 — MRT + 조명)
  └─► pbr (IBL)
        ├─► soap_bubble (박막 간섭 + SSR)
        └─► path_tracer (광선 하나부터 오프라인 렌더러까지)

portals (독립적 렌더링 기법: 스텐실 + ray query)

oit (투명한 것의 순서)
  └─► antialiasing (픽셀을 덮은 비율: 확률적 투명 = 알파 투 커버리지, path tracer의 TAA)

neural_image (뉴럴 렌더링의 첫 단계: 표현과 미분. 목표 그림은 path_tracer가 만든다)
  └─► gaussian_splatting (3D 가우시안 그리기. 순서 문제는 oit, 픽셀보다 작은 것은 antialiasing)
        └─► radiance_fields (사진에서 장면 배우기. 사진은 path_tracer가 찍는다)
              └─► inverse_rendering (색을 재질과 빛으로 나누고 모양도 찾기)

multithreading (독립적 — 스레드와 동기화)
```

## 빌드

```bash
git submodule update --init
git -C external/Vulkan-Hpp submodule update --init Vulkan-Headers
.\dev run <example>
```

다른 컴파일러와 리눅스 빌드는 [README](../README.md#environment--setup) 참고.
