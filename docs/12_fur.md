# Fur

## 개요

구, 여우, 사과, 헬멧, 배, 수식으로 만든 도형, 그리고 임의의 glTF에 털을 입힌다. 털을 층으로 흉내 내는 **shell**과, 진짜 곡선을 compute shader로 움직이는 **strand**를 같은 장면에서 비교한다.

```
.\dev run fur -Config Release --step 6 --model fox --look soft
```

| `--step` | 바뀌는 것 |
| --- | --- |
| 1 | shell: 모델을 조금씩 부풀려 여러 번 그리고, 층마다 점만 남긴다 |
| 2 | shell에 조명, 깊이에 따른 어둠, 중력과 바람 |
| 3 | strand: 표면에 고르게 심은 가닥을 카메라를 향한 띠로 그린다 |
| 4 | strand를 compute shader로 시뮬레이션한다. 마우스로 다듬을 수 있다 |
| 5 | 털 전용 조명(Kajiya-Kay, Marschner)과 그림자 |
| 6 | 뭉침, 곱슬, 잔털, 가는 끝, 픽셀보다 얇은 가닥 처리 |
| 7 | 재질: 철, 금, 구리, 유리, 호박, 플라스틱, 네온, 기름막. 하늘(IBL)을 비추는 PBR |
| 8 | 수명: 맨살에서 자라고, 빠져서 바닥에 떨어지고, 다시 자란다 |

- 모델: `--model sphere|fox|apple|helmet|ship|torus|knot|cube|seashell`, 다른 파일은 `--model-file 경로.gltf`
- 스타일(6단계부터 모두 보인다): `--look soft|long|curly|wet|hedgehog|peach|wavy|ringlets|poodle|afro|fluffy|wool|shaggy|matted|swirl`. 값 하나씩은 `--set noise=0.5 curl-radius=0.03`(`length radius taper random-length curl-radius curl-turns flat-curls zigzag random-curls locks clump frizz noise noise-size patchy undercoat lay gravity stiffness`), 아무 스타일이나 `--random-fur 번호`, 길이: `--length 0.02..2`
- 여우 동작: `--animation 0|1|2` (달리기, 두리번, 걷기, -1은 멈춤), `--animation-speed 0..3`, `--path stand|circle`. `circle`이면 제자리가 아니라 원을 그리며 나아가고 카메라가 따라간다 (`--preset running-fox`)
- 지형(7단계): `--model hills|dunes|mountain|island|valley|terraces|planet`
- 풀(7단계): `--grass lawn|meadow|tall|wheat|reeds|lavender|dry|frozen|alien`. 지형이 아닌 모델에도 심을 수 있다 (`--model helmet --grass meadow`)
- 재질(7단계): `--material own|leaf|hair|iron|gold|copper|glass|amber|plastic|neon|oil`, 털이 나는 곳: `--pattern all|top|stripes|spots|mohawk`
- 프리셋(7단계): `--preset steel-wool|iron-hedgehog|glass-urchin|gold-fox|copper-curls|neon-anemone|oil-helmet|grass-hills|mohawk-helmet|hairy-ship|amber-shell|plastic-brush|own-helmet|own-ship|flower-hills|wheat-field|reed-valley|alpine|hairy-planet|running-fox|neon-runner|poodle-fox|ringlet-fox|wavy-fox|fluffy-fox|shaggy-fox|matted-fox|swirl-fox|sheep|afro|candy-wool|gold-ringlets`
- `--dye 0..1`: 다른 재질의 가닥에도 모델의 텍스처 색을 섞는다 (`--model apple --material glass --dye 1`). `--vary 0..1`: `own`에서 부위별 차이의 크기
- 마우스(4단계부터): 왼쪽 빗기, 오른쪽 불기, 가운데 자르기. 왼쪽 버튼의 역할은 UI에서 바꾼다. "grow back"이 원래대로 되돌린다
- 수명(8단계): `--grow-seconds 4 --fall-rate 0.03 --grow-again 1 --start-bare 1`. 왼쪽 버튼에 "pluck"(뽑기)과 "grow"(자라게 하기)가 더 생긴다. UI의 "all fall out"은 털갈이
- `--brush comb|blow|trim|pluck|grow`: 창 없이 실행할 때 붓이 스스로 움직인다

## 한 프레임

```
skin.comp        정점을 뼈대에 맞춰 옮긴다. 이후의 모든 패스가 이 결과를 읽는다
pick.comp        마우스 광선과 모든 삼각형을 검사해 가장 가까운 점을 찾는다 (atomicMin)
strand_sim.comp  가닥마다 invocation 하나: Verlet → 원래 모양으로 → 길이 유지
shadow pass      빛에서 본 깊이
scene pass       바닥, 몸, shell 또는 strand (MSAA 4x, HDR)
composite        톤 매핑과 UI
```

시뮬레이션은 1/120초의 고정 간격으로 돈다. 그럴 필요가 없는 프레임은 마지막 상태를 다시 그린다.

## 눈여겨볼 곳

- **부드러운 법선** (`loadModel`): 로우폴리 여우는 삼각형마다 법선이 달라서, 그대로 부풀리면 모서리마다 층이 찢어진다. 같은 위치의 정점끼리 법선을 평균한다.
- **고르게 심기** (`growRoots`): 삼각형을 넓이에 비례해 고르고, 그 안에서 균일하게 점을 잡는다.
- **동작과 이동** (`updateFox`): 발이 땅을 딛고 뒤로 가는 속도를 클립에서 재어, 그만큼 앞으로 옮긴다. 동작을 바꾸면 0.25초 동안 두 자세의 행렬을 섞는다. 가닥은 월드 좌표로 시뮬레이션하므로 이동에 따로 할 일이 없다. 털은 뒤로 눕고, 빠진 털은 지나온 자리에 남는다. 기억이 없는 shell에는 맞바람을 더한다.
- **바닥** (`strand_sim.comp`): 바닥 밑으로 내려간 점은 바닥으로 올리고, 그 마디가 짧아진 만큼 수평으로 펴서 길이를 지킨다.
- **스타일** (`restPoint`): 이웃과 얼마나 비슷한지가 인상을 정한다. `frizz`는 점마다 다른 난수, `noise`는 쉬는 자세의 공간에 깔린 매끄러운 노이즈라 이웃이 함께 휜다. `locks`는 다발이 나선의 위상을 함께 쓰게 해 타래로 보이게 한다. `undercoat`는 일부를 짧은 속털로 만든다.
- **둥근 곱슬** (`strand.vert`, `strandDetail`): 한 바퀴에 점이 5개쯤이라, 곱슬일 때만 점 사이를 Catmull-Rom 곡선으로 두 배로 나눠 그린다.
- **길이 유지** (`strand_sim.comp`): 뿌리에서 끝으로 한 번에 맞추는 follow-the-leader. 옮긴 양의 90%를 이전 위치에도 더해 끝이 채찍처럼 튀지 않게 한다.
- **털 속 그림자** (`lightVisibility`): 빛이 처음 만난 가닥에서 얼마나 깊은지로 빛을 줄인다. 가닥을 하나씩 세지 않는 근사다.
- **얇은 가닥** (`strand.frag`): 폭을 1픽셀로 유지하고 투명하게 만든다. 정렬 대신 샘플마다 확률로 덮는다.

- **원기둥으로 본 재질** (`material.glsl`): 띠의 폭 방향 위치 `h`(-1~1)로 원기둥의 법선을 되살리고, 그 법선으로 GGX와 IBL을 계산한다. 가닥이 한 픽셀보다 얇으면 법선 셋의 평균을 쓴다.
- **유리 가닥** (`shadeCylinder`): 단면은 원이다. 빛은 들어갈 때와 나올 때 같은 각도로 꺾이고, 가닥 방향 성분은 그대로다. 비스듬한 빛은 굴절률을 `sqrt(n² - sin²θ) / cosθ`로 바꾸면(Bravais) 2D 문제로 풀린다. 지나온 길이만큼 색이 짙어진다.

- **모델의 재질을 물려받기** (`dye.comp`, `--material own`): 시작할 때 한 번, 가닥마다 뿌리 자리의 색·금속성·거칠기·발광을 텍스처에서 읽어 저장한다. 금속 위에는 짧고 굵고 뻣뻣한 철사가, 천 위에는 긴 털이 난다. 재질이 여러 개인 모델은 텍스처 배열과 정점마다 둔 재질 번호로 처리한다. 구멍(alpha)에는 나지 않는다.
- **수명** (`live`, `strand_sim.comp`): 가닥마다 자란 정도, 빠진 뒤의 시간, 바닥에 닿은 시간을 저장한다. 빠진 가닥은 첫 점도 자유로워져 떨어지고, 공기 저항은 털에서 크고 철사에서 작다.
- **풀** (`applyGrass`, `strand.vert`): 풀잎도 가닥이다. 일부 가닥은 끝을 굵게 하고 다른 색을 칠해 꽃이나 이삭으로 만든다. 잎은 얇아서 빛을 등지면 밝게 비친다.
- **지형** (`terrain.hpp`): noise를 크기를 바꿔 가며 더한 높이. 높이와 기울기로 흙·바위·모래·눈·물을 정하고, 풀이 자랄 만한 정도를 정점에 함께 저장한다.

## 웹

브라우저에서도 8단계까지 모두 돈다 ([10_web.md](10_web.md)). 모델의 텍스처들은 배열 바인딩 대신 텍스처 하나의 층으로 복사하고, 그림자 맵은 필터 없이 읽는다. GPU 시간은 표시되지 않는다.

## 한계

재질의 반사와 굴절은 하늘과 바닥만 본다. 다른 가닥이나 몸은 비치지 않고, 그쪽을 향한 광선에는 어림한 색을 쓴다. 유리 가닥은 서로 비쳐 보이지 않는다. 떨어지는 가닥은 바닥에만 닿고, 몸이나 지형, 다른 가닥은 통과한다.


가닥끼리는 부딪히지 않고, 몸과의 충돌은 뿌리 주변을 평면으로 본 근사다. 그래서 `--length 1`처럼 아주 길면 가슴의 털이 다리를 통과해 보인다. 고치려면 뼈마다 캡슐 같은 충돌체가 필요하다. 달리는 속도는 발마다 조금씩 달라서 한 값으로 맞춘 것이라 발이 약간 미끄러진다. shell의 무늬는 텍스처 좌표 대신 3D 격자로 만들어서, 가까이 보면 격자 방향이 드러난다.

## 참고

- Lengyel et al., *Real-Time Fur over Arbitrary Surfaces* (2001)
- Kajiya, Kay, *Rendering Fur with Three Dimensional Textures* (1989)
- Marschner et al., *Light Scattering from Human Hair Fibers* (2003)
- Karis, *Physically Based Hair Shading in Unreal* (2016)
- Müller et al., *Fast Simulation of Inextensible Hair and Fur* (2012)
