# Sky

## 개요

구름이 흐르고, 뭉치고, 흩어지고, 새로 생기는 하늘을 그린다. 태양은 시간에 따라 뜨고 지며, 하늘과 구름의 색은 정해 둔 색이 아니라 공기, 물방울, 얼음 결정의 산란에서 나온다. 열 가지 구름 속(genus)은 직접 고르는 것이 아니라 날씨 값에서 정해지고, 지금 하늘에 있는 구름의 라틴어 이름이 UI에 나온다.

```
.\dev run sky -Config Release
.\dev run sky -Config Release --preset mixed --time 17.6 --sun-speed 0.6   # 노을
.\dev run sky -Config Release --dome                                       # 하늘 전체를 원 안에
.\dev web sky
```

- 시선은 태양을 따라가고, 해가 지면 달로 천천히 돌아간다. 끌거나 화살표 키로 돌리면 따라가기가 꺼지고, UI의 체크 상자를 다시 켜면 부드럽게 돌아간다. 처음부터 끄려면 `--follow 0`. `--yaw`나 `--pitch`를 주면 처음부터 꺼져 있다
- 왼쪽으로 끌기: 둘러보기(방향키도 같다)
- 오른쪽 클릭: 그 방향에 있는 구름이나 빛의 현상 이름을 패널과 클릭한 자리에 라틴어(영어)와 한국어로 보여 준다
- 휠: 화각(기본 70°). 넓은 화각에서 구석의 구름이 길게 늘어나지 않도록 투영을 조금 휘었다(`kBend`). 그래서 지평선도 넓게 보면 조금 휜다
- 가운데 버튼(휠 클릭)을 누르는 동안: 시간이 최대 8배, 구름은 32배 빨라진다
- UI의 help 버튼: 조작 방법
- `--pick x y`: 그 자리(화면 비율 0~1)의 이름을 끝날 때 출력한다
- `--show plane|hole|lightning`: 가끔 오는 것을 시작부터 보여 준다
- `--blow x0 y0 x1 y1`: 시작할 때 1초 동안 부는 바람. 마우스에는 연결되어 있지 않다
- `--preset`: `clear`, `fair`, `wisps`, `mackerel`, `halo`, `mixed`, `overcast`, `rain`, `breaking`, `storm`, `lens`. 하늘의 **상태**이고, 바꾸면 `--transition`초에 걸쳐 옮겨 간다
- `--wander 0|1`: `--hold`초마다 다음 상태로 스스로 넘어간다(기본값 1)
- 태양: `--time 0..24`, `--sun-speed`(1초에 몇 분), `--latitude`(기본값은 서울, 37.57°), `--day`
- 구름: `--cloud-speed`(실제의 몇 배, 기본 10. 가운데 버튼을 누르는 동안은 그 32배), `--cloud-time`(다른 배치), `--droplet`(물방울 지름, µm)
- 품질: `--scale 1|2|4`, `--steps`, `--map`
- `--check-optics`: 위상함수의 적분과 무리, 무지개의 각도를 출력한다

## 날씨에서 구름으로

유체 시뮬레이션이 아니라 경험 규칙이다(`weather.cpp`).

| 값 | 하는 일 |
| --- | --- |
| 습도 (하, 중, 고층) | 그 층의 구름 양. 하층 습도는 구름 밑면도 정한다: 기온과 이슬점의 차이 1도마다 125 m |
| 불안정도 | 0이면 판(Stratus), 올리면 덩어리(Cumulus), 1에 가까우면 탑(Cumulonimbus) |
| 기압 | 높으면 공기가 가라앉아 구름이 준다. 공기의 양과 지평선의 굴절도 바꾼다 |
| 기온 | 층의 높이, 굴절 |
| 바람, 시어 | 흐르는 속도, 높이에 따른 차이, Cirrus의 늘어진 모양 |

기압만으로는 구름의 종류가 정해지지 않는다. 그래서 기압은 다른 값을 거드는 역할이다.

가장 강한 층이 주인공이 되고, 나머지는 양을 줄여 그 빈 곳에 놓는다. 날씨가 바뀔 때는 하늘 전체가 한꺼번에 변하지 않고, 여기저기 흩어진 곳에서 먼저 시작해 번진다. 덩어리는 조각에서 모이고 조각으로 흩어진다. 권운은 여러 곳에서 옅게 생겨 옅게 사라진다.

층구름의 판(Stratus, asperitas, Nimbostratus)은 두께와 밀도가 자리마다 달라서 얇은 곳으로 빛이 비치고, 밑면에는 크고 작은 덩어리와 찢긴 자락이 달린다. 비를 내리는 두꺼운 판일수록 더 크게 달린다.

| 층 | 구름 | 밑면 |
| --- | --- | --- |
| 하층 | Cumulus, Stratocumulus, Stratus, Nimbostratus, Cumulonimbus | 0.45~2.2 km, 덩어리마다 최대 1.9 km 더 높다 |
| 중층 | Altocumulus, Altostratus | 약 2.5~5.5 km, 여러 단 |
| 고층 | Cirrus, Cirrocumulus, Cirrostratus | 약 6.2~10.6 km, 여러 단 |

날씨에서 함께 나오는 변종과 부속 구름:

| 이름 | 언제 |
| --- | --- |
| lenticularis 렌즈구름 | 안정한 공기에 강한 바람(`lens`). 구름은 제자리에 서 있고 공기가 지나간다 |
| radiatus 방사구름 | 바람이 강하고 조금 불안정할 때. 나란한 줄이 원근 때문에 한 점에서 퍼져 보인다 |
| undulatus 파도구름 | 높이에 따라 바람이 다를 때 |
| asperitas 거친물결구름 | 얇은 층구름에 바람이 불 때 |
| virga 꼬리구름 | 중층은 습하고 그 아래는 마른 때. 내리다가 마른다 |
| lacunosus 벌집구름, cavum 구멍구름 | 덩어리진 고적운에서 가끔 |
| 골안개 | 바람이 약한 맑은 아침 |

비행기와 비행운, 구멍구름, 번개는 가끔 온다. 비행운은 고층이 마르면 몇 km 만에 사라지고, 습하면 오래 남아 퍼지고 바람에 휜다. 비행기는 실제보다 다섯 배쯤 크게 그린다.

토네이도, 벽구름, 두루마리구름, 삿갓구름, 깃발구름, 유방구름 따위는 넣지 않았다. 규칙과 노이즈로 만들면 인위적으로 보이거나, 땅에서는 보이지 않는 것이다.

## 한 프레임

1. `transmittance`, `many`, `sky_view`, `ambient`: 대기. Hillaire 2020의 표 네 개
2. `weather`: 위에서 본 구름 지도. 덩어리마다 수명이 있어서 자라고, 합쳐지고, 사라진 뒤 다른 곳에서 다시 생긴다
3. `clouds`: 픽셀마다 모든 층을 지나며 빛을 모은다. `--steps`가 모자라면 걸음을 늘려서라도 가장 높은 층까지 간다. 구름 앞의 공기, 구름이 공기에 드리운 그늘(빛줄기)도 여기서 구한다
4. `temporal`: 지난 프레임을 시선과 바람만큼 옮겨 합친다
5. `compose`: 하늘, 태양, 달, 별, 능선, 노출

오른쪽 클릭이 있는 프레임에는 `pick.comp`가 한 번 더 돈다. 같은 밀도 함수로 한 방향을 지나며 구름의 종류마다 뒤를 얼마나 가리는지 더해 버퍼에 쓴다. CPU는 그 값, 그리고 태양과 이루는 각도로 이름을 고른다(`names.cpp`). 한글은 필요한 글자만 담은 Noto Sans KR(OFL)이고 `scripts/korean_font.py`로 만든다. `names.cpp`에 새 글자를 쓰면 다시 만들어야 한다.

3D 노이즈 두 장(128³, 32³)은 시작할 때 compute로 한 번 만든다.

시간(RTX 3070 Ti, 1280x1080, `--scale 1`, 200프레임 실행): 구름이 거의 전부다. `--scale 2`면 구름을 한 프레임에 픽셀의 1/4만 그린다(웹의 기본값).

| 프리셋 | 대기와 날씨 | 구름 | 나머지 |
| --- | --- | --- | --- |
| mixed | 1.6 ms | 17.9 ms | 0.2 ms |
| storm | 1.8 ms | 15.6 ms | 0.2 ms |
| overcast | 1.4 ms | 29.4 ms | 0.2 ms |
| rain | 1.5 ms | 38.5 ms | 0.2 ms |

## 빛

| 무엇 | 방법 | 보이는 것 |
| --- | --- | --- |
| 공기 | Rayleigh, 연무, 오존 | 파란 하늘, 노을, 해가 진 뒤의 푸른 빛 |
| 굴절 | Bennett, Sæmundsson의 식 | 지평선에서 납작한 태양, 조금 늦은 일몰 |
| 물방울 | Mie 이론, 시작할 때 CPU에서 | 태양 쪽의 밝은 테두리, 광환(corona) |
| 얼음 결정 | 무작위로 돌린 육각기둥에 광선 50만 개 | 22°와 46° 무리 |
| 누운 판 모양 결정 | 식 | 환일(sundog), 천정호, 수평호(태양이 58°보다 높을 때), 무리해테, 해기둥 |
| 누운 기둥 모양 결정 | 식 | 22° 무리에 닿는 상단·하단접호 |
| 얇은 가장자리의 물방울 | 어림한 색띠 | 꽃구름(채운) |
| 빗방울 | 공을 지나는 광선 | 무지개와 2차 무지개 |
| 여러 번 산란 | Wrenninge 2013의 합 | 두꺼운 구름 속의 밝기 |

`--check-optics`의 결과(680, 550, 440 nm):

| | 계산 | 알려진 값 |
| --- | --- | --- |
| 무리 | 22.0°, 22.3°, 22.7° | 약 22°, 안쪽이 빨강 |
| 무지개 | 137.8°, 138.1°, 138.9° | 약 138° (태양 반대쪽에서 42°) |
| 2차 무지개 | 129.6°, 128.9°, 127.5° | 약 129° (51°) |
| 물방울의 평균 코사인 | 0.84~0.85 | 약 0.85 |

## 한계

- 구름은 규칙과 노이즈로 만든 모양이다. 실제 대류를 풀지 않는다.
- 여러 번 산란한 빛은 근사다. `cloudLight()` 하나에 모아 두었으므로, 나중에 학습한 함수로 바꿔 비교할 수 있다.
- 색은 파장 셋으로만 계산한다. 달은 언제나 보름달이고 태양 반대쪽에 있으며, 실제보다 여섯 배 크게 그린다. 달빛에서는 무리와 무지개의 색이 거의 보이지 않는다.
- 밤은 다섯 배 빨리 지나간다.

## 참고

- Hillaire 2020, [Sky and Atmosphere](https://diglib.eg.org/handle/10.1111/cgf14050) · 2016, [Frostbite의 하늘과 구름](https://media.contentapi.ea.com/content/dam/eacom/frostbite/files/s2016_pbs_frostbite_sky_clouds.pdf)
- Schneider 2015, [Horizon Zero Dawn의 구름](https://www.advances.realtimerendering.com/s2015/The%20Real-time%20Volumetric%20Cloudscapes%20of%20Horizon%20-%20Zero%20Dawn%20-%20ARTR.pdf) · 2022, [Nubis Evolved](https://advances.realtimerendering.com/s2022/SIGGRAPH2022-Advances-NubisEvolved-NoVideos.pdf) · 2023, [Nubis Cubed](https://advances.realtimerendering.com/s2023/Nubis%20Cubed%20(Advances%202023).pdf)
- Wrenninge 외 2013, [Oz: The Great and Volumetric](https://fpsunflower.github.io/ckulla/data/oz_volumes.pdf)
- Webanck 외 2018, [Procedural Cloudscapes](https://hal.archives-ouvertes.fr/hal-01730789v1): 구름 종류별 높이
- Jendersie, d'Eon 2023, [Mie 산란의 근사](https://research.nvidia.com/labs/rtr/approximate-mie): 표 대신 쓸 수 있는 식
- Sadeghi 외 2012, [무지개](https://cs.dartmouth.edu/~wjarosz/publications/sadeghi11physically.html) · Hong, Baranoski 2003, [무리](https://cs.uwaterloo.ca/research/tr/2003/26/report.pdf)
- WMO, [International Cloud Atlas](https://cloudatlas.wmo.int/en/useful-concepts.html)
- 안개와 연기: Wronski의 froxel 방식을 쓰는 [Godot의 volumetric fog](https://godotengine.org/article/fog-volumes-arrive-in-godot-4)
