# Neural Image

## 개요

이미지 한 장을 네 가지 방법으로 **학습**해서 비교한다. 뉴럴 렌더링 예제들의 첫 단계이고, 묻는 것은 두 가지다. 장면을 무엇에 담는가? 렌더링을 어떻게 미분하는가? 학습도 그리기도 모두 Vulkan compute이고 Python은 쓰지 않는다. 미분은 Slang이 컴파일할 때 만든다.

```
.\dev run neural_image -Config Release
.\dev run neural_image -Config Release --step 4 --shrink 3   # 가우시안을 작게 그려 하나씩 보기
```

| `--step` | 담는 곳 | 숫자의 수 | 크기 |
| --- | --- | --- | --- |
| 0 | 넷을 나란히 (기본) | | |
| 1 | 좌표를 받는 MLP | 8,707 | 34.0 KB |
| 2 | 좌표의 사인·코사인을 받는 MLP | 8,935 | 34.9 KB |
| 3 | 특징 격자(40², 16², 채널 4)와 작은 MLP | 8,867 | 34.6 KB |
| 4 | 2D 가우시안 1,116개 | 8,928 | 34.9 KB |

- 학습: `--steps`(끝), `--iterations`(프레임마다), `--batch`(스텝마다 픽셀 수), `--rate`, `--seed`
- 방법별: `--bands 0..8`(2번의 파동 수), `--gaussians N`(4번)
- 보기: `--show-error`(차이 4배), `--zoom`, `--middle x y`, `--shrink`. 창에서는 끌어서 옮긴다
- `--image 파일`, `--size`: 다른 그림. 가운데 정사각형을 쓴다
- `--log 파일.csv`: 프레임마다 PSNR 기록
- `--check-gradients`: 미분 검사. 틀리면 종료 코드가 0이 아니다

`slangc`가 있어야 빌드되고(없으면 이 예제만 건너뛴다), GPU가 `shaderBufferFloat32AtomicAdd`를 지원해야 한다. 그래서 웹 버전은 없다.

## 한 스텝

1. `train1..4`: 스레드마다 무작위 픽셀 하나. `bwd_diff(loss<Model>)`이 기울기를 `gradients`에 더한다.
2. `adam`: 스레드마다 숫자 하나. 갱신하고 기울기를 0으로 되돌린다.

그 뒤 프레임마다 한 번 `evaluate1..4`가 그림 전체를 구하고 오차를 잰다. 네 방법은 `IModel`의 `color(position)`만 다르다(`shaders/neural_image/train.slang`).

버퍼를 읽는 일에는 미분이 없으므로, `load4`와 `loadSparse`에 `[BackwardDerivative]`로 "기울기는 저 버퍼에 더하라"고 알려 준다. 직접 쓴 미분은 둘 더 있다.

- `layerBackward`: 행렬곱. 자동으로도 되지만, 그렇게 만든 1번의 셰이더는 1.5 MB이고 컴파일에 12초가 걸렸다(직접 쓰면 0.29 MB).
- `allBackward`: 가우시안의 합. 합의 미분에는 합이 필요 없으므로, 중간값을 천 번 저장하는 대신 항마다 다시 계산한다.

## 결과

RTX 3070 Ti, Release, 512×512, 10,000스텝, 스텝마다 8,192픽셀. 시간은 다른 프로그램이 GPU를 함께 쓰는 동안 잰 것이라 빠른 쪽 10%의 경계를 쓴다.

| 방법 | PSNR | 학습 한 스텝 | 그림 한 장 |
| --- | --- | --- | --- |
| 1 MLP | 20.9 dB | 0.34 ms | 1.91 ms |
| 2 MLP + 파동 | 25.4 dB | 0.30 ms | 2.63 ms |
| 3 격자 + MLP | 27.1 dB | **0.06 ms** | **0.28 ms** |
| 4 가우시안 | **27.2 dB** | 0.94 ms | 1.60 ms |

seed에 따라 1번은 0.6 dB, 2번은 0.8 dB, 나머지는 0.1 dB쯤 달라진다. 3번과 4번의 차이는 이 그림 한 장에서 잰 것이라 우열로 볼 수 없다.

4번의 시간은 픽셀마다 가우시안을 전부 계산해서 느린 것이다. 원래 장점인 래스터화는 다음 단계에서 쓴다.

## 미분 검사

수치 미분 `(loss(p+e) - loss(p-e)) / 2e`와 비교한다. ReLU가 꺾이는 점을 넘으면 수치 쪽이 틀리므로, `e`를 줄일 때 차이도 0으로 가는지를 본다. 가장 작은 `e`에서 2% 안이어야 통과한다.

| e | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| 0.004 | 1.66% | 2.71% | 4.99% | 3.07% |
| 0.001 | 0.71% | 1.56% | 0.76% | 0.197% |
| 0.00025 | 0.15% | 0.84% | 0.08% | 0.014% |

표는 한 번 실행한 값이다. 기울기를 더하는 순서가 매번 달라 학습 결과가 조금씩 다르고, 같은 `e = 0.00025`에서도 1~3번은 0.05~1.1% 사이에서 흔들린다.

## 느렸던 이유

처음에는 1번이 한 스텝에 4.28 ms였다. 기울기를 `WaveActiveSum`으로 모아 한 스레드만 atomic으로 더했는데, 병목은 atomic이 아니라 **숫자 8,707개마다 한 번씩 서로를 기다리는 것**이었다. 배치를 1/8로 줄여도 3.53 ms였다. 지금은 그룹의 64픽셀이 활성값을 `groupshared`에 모으고, 스레드들이 행렬곱 `dyᵀ x`를 나눠 계산한다. 결과는 같고 0.34 ms다.

## 참고

- Tancik 외 2020, [Fourier Features](https://arxiv.org/abs/2006.10739) (2번) · Rahaman 외 2018, [Spectral Bias](https://arxiv.org/abs/1806.08734)
- Müller 외 2022, [Instant NGP](https://arxiv.org/abs/2201.05989) (3번의 생각. 여기서는 해시 없이 격자 둘만 쓴다)
- Zhang 외 2024, [GaussianImage](https://arxiv.org/abs/2403.08551) (4번. 가우시안을 섞지 않고 더한다. 압축은 하지 않는다)
- Kingma, Ba 2014, [Adam](https://arxiv.org/abs/1412.6980) · He 외 2015, [초기값](https://arxiv.org/abs/1502.01852)
- [Slang 자동 미분 안내서](https://shader-slang.org/slang/user-guide/autodiff.html)

목표 그림은 `path_tracer --step 7 --limit 20 --samples 4096`의 결과다.
