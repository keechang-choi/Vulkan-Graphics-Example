# Multithreading

## 개요

CPU에서 계산하는 새 떼(boids)를 새 한 마리마다 draw call 하나로 그린다. 같은 장면을 스레드를 나누는 방법만 바꿔 가며 비교한다.

```
.\dev run multithreading -Config Release --step 5
```

| `--step` | 바뀌는 것 |
| --- | --- |
| 1 | 스레드 하나가 입력, GUI, 시뮬레이션, 기록, 제출을 차례로 한다 |
| 2 | secondary command buffer에 기록한다. 스레드는 아직 하나 |
| 3 | 여러 스레드가 secondary command buffer를 나눠 기록한다 |
| 4 | 시뮬레이션이 자기 스레드에서 일정한 주기로 돈다. 렌더러는 두 상태 사이를 보간한다 |
| 5 | 렌더링도 자기 스레드에서 한다. 메인 스레드에는 창 이벤트와 ImGui만 남는다 |

옵션: `--birds`, `--threads`, `--rate`, `--no-interpolation`, `--main-load`, `--simulation-load`, `--render-load`(ms), `--realtime`(`--headless`에서 실제 시간으로 실행).

## 규칙

- **command pool은 스레드마다, frame in flight마다 하나.** 한 번에 한 스레드만 쓸 수 있고, GPU가 그 안의 버퍼를 다 쓴 뒤에만 reset할 수 있다. 그 frame의 fence가 이를 보장한다.
- **큐는 한 스레드만 쓴다.** 5단계에서는 렌더 스레드만 submit과 present를 한다.
- **완성된 데이터만 넘긴다.** 새들의 상태는 `shared_ptr<const ...>`로 바꿔 끼운다. lock은 포인터를 복사하는 동안만 잡는다.
- **ImGui의 draw data는 복사해서 넘긴다.** 다음 `NewFrame()`에서 재사용되기 때문이다. 복사본은 메인 스레드에서만 만들고 지운다.
- **swapchain은 메인 스레드가 다시 만든다.** GLFW 창 함수는 메인 스레드에서만 부를 수 있다. 렌더 스레드는 `swapChainOutdated()`에서 멈춰 기다린다.

`--fixed-dt`(`--headless` 포함)에서는 스레드들이 한 프레임씩 맞춰 진행하므로 다섯 단계의 그림이 완전히 같다.

## 파일

- `flock.*` 새 떼 계산. Vulkan도 스레드도 모른다
- `thread_pool.hpp` 일을 기다리는 스레드들
- `timeline.hpp` 스레드마다 언제 무엇을 했는지 기록해 UI에 그린다
- `multithreading.*` 나머지

참고: [SaschaWillems/Vulkan multithreading](https://github.com/SaschaWillems/Vulkan/tree/master/examples/multithreading)
