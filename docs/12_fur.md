# Fur

## 개요

구, 여우, 사과에 털을 입힌다. 털을 층으로 흉내 내는 **shell**과, 진짜 곡선을 compute shader로 움직이는 **strand**를 같은 장면에서 비교한다.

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

- 모델: `--model sphere|fox|apple`, 스타일: `--look soft|long|curly|wet|hedgehog|peach`, 여우 동작: `--animation -1..2`
- 마우스(4단계부터): 왼쪽 빗기, 오른쪽 불기, 가운데 자르기. 왼쪽 버튼의 역할은 UI에서 바꾼다. "grow back"이 원래대로 되돌린다
- `--brush comb|blow|trim`: 창 없이 실행할 때 붓이 스스로 움직인다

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
- **길이 유지** (`strand_sim.comp`): 뿌리에서 끝으로 한 번에 맞추는 follow-the-leader. 옮긴 양의 90%를 이전 위치에도 더해 끝이 채찍처럼 튀지 않게 한다.
- **털 속 그림자** (`lightVisibility`): 빛이 처음 만난 가닥에서 얼마나 깊은지로 빛을 줄인다. 가닥을 하나씩 세지 않는 근사다.
- **얇은 가닥** (`strand.frag`): 폭을 1픽셀로 유지하고 투명하게 만든다. 정렬 대신 샘플마다 확률로 덮는다.

## 한계

가닥끼리는 부딪히지 않고, 몸과의 충돌은 뿌리 주변을 평면으로 본 근사다. shell의 무늬는 텍스처 좌표 대신 3D 격자로 만들어서, 가까이 보면 격자 방향이 드러난다.

## 참고

- Lengyel et al., *Real-Time Fur over Arbitrary Surfaces* (2001)
- Kajiya, Kay, *Rendering Fur with Three Dimensional Textures* (1989)
- Marschner et al., *Light Scattering from Human Hair Fibers* (2003)
- Karis, *Physically Based Hair Shading in Unreal* (2016)
- Müller et al., *Fast Simulation of Inextensible Hair and Fur* (2012)
