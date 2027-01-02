# Sky: clouds, sun and weather that never stop changing

Date: 2026-12-28. Branch: `sky-clouds` (from main 78ec487). Example: `sky`.

Status: approach A picked by the user; they asked for a plan and, if it holds
up, the implementation on a branch of its own. Design and plan are one document.

## Intent

The user read a picture book about cloud watching and wants to see such a sky:
several kinds of clouds at once that drift, grow together, dissolve and appear
again, while the sun rises, sets and changes the color of everything. How it
looks matters more than how fast it is.

## Goals

- The whole sky around the viewer. Only the view turns and zooms.
- Everything is continuous: weather, time of day, single clouds. Presets are
  states of the sky, not kinds of clouds, and are reached gradually.
- The ten genera, with their Latin names, come out of the weather.
- Colors come from scattering: air, haze, ozone, droplets, ice crystals. The low
  sun is refracted by the air.
- The sun follows the time of day, and time runs at an adjustable speed.
- Runs in the browser from the same sources.

## Not goals

`--step`, interaction with clouds, flying through them, fluid simulation, neural
rendering (see below), exact weather prediction.

It would be a failure if clouds popped in, if a preset change looked like a cut,
or if the clouds looked like one texture sliding by.

## Approaches

| | Trade-off | |
| --- | --- | --- |
| **A. Procedural density, approximate multiple scattering** | rules instead of physics | picked |
| B. A, with a small network for multiple scattering | better light inside thick clouds, needs a reference renderer and training | later: `cloudLight()` is one function that can be replaced |
| C. Fluid simulation | real growth, but too coarse for a whole sky, hard to steer | no |
| Gaussians, NeRF | shape and light frozen as learned | no |

## What pressure can and cannot do

Pressure alone does not decide the kind of cloud. The sliders are humidity in
three levels, instability, lift by pressure, temperature, wind and shear:

- cloud base = 125 m per degree between temperature and dew point (which follows
  from the humidity)
- high pressure means sinking air: less cover, lower tops
- instability turns sheets into heaps, and heaps into towers
- pressure and temperature also scale the refraction at the horizon, pressure
  the amount of air

## How a frame is made

| Pass | Size | What |
| --- | --- | --- |
| noise (once) | 128³, 32³ | Perlin-Worley and Worley, tiling |
| transmittance (when the air changes) | 256 x 64 | light left after the way to the sun |
| multiple scattering (same) | 32 x 32 | Hillaire 2020 |
| sky view | 256 x 192 | light of the clear sky by direction, sun and moon |
| ambient | 2 x 1 | average light from above and from the ground |
| weather | 1024² | cover, height and kind of each layer around the viewer |
| clouds | a part of the window | marches through all layers, two targets: light and transmittance, distance |
| temporal | window | puts frames together, follows turning and wind |
| compose | window | sky, sun, stars, ground, clouds, exposure, tone mapping |

Only the noise needs something new on the web: 3D textures in `vk_webgpu.cpp`.
All else is drawn as full-screen passes.

Numbers that would lose digits with a planet of 6360 km in 32 bits (heights) are
computed from the difference to the radius.

### Clouds

- Low (Cumulus, Stratocumulus, Stratus, Nimbostratus, Cumulonimbus): cells with
  a life of their own (grow, merge, dissolve, start again elsewhere), blended
  with a sheet. Profile by height, billows cut out by noise, wisps at the base.
  Cumulonimbus spreads into an anvil.
- Middle (Altocumulus, Altostratus): small heaps in waves, or a sheet.
- High (Cirrus, Cirrocumulus, Cirrostratus): fibers drawn out by the shear,
  ripples, or a veil.
- Each level moves with its own wind.
- Rain below thick clouds.

### Light

- Droplets: Mie theory on the CPU for the chosen droplet size, as a table over
  the angle. Contains corona, fogbow and glory without extra code.
- Ice: rays through randomly turned hexagonal prisms on the CPU, also a table:
  22° and 46° halo. Plates that lie flat add sundogs and the circumzenithal arc
  by formula.
- Rain: rays through a sphere: both rainbows.
- Many scattering events: sum of octaves (Wrenninge 2013); steps integrated as in
  Hillaire 2016. Light from the sky and the ground as ambient.
- Air between the viewer and a cloud, and the shadows of clouds in it.

## Plan

Each part is built, run headless without validation errors and looked at before
the next one.

1. Skeleton, air, sun by time of day, ground, stars, exposure. Check: noon,
   sunset, twilight.
2. 3D noise, weather map, low clouds, light in them, temporal pass.
3. Middle and high clouds, rain, tables of phase functions. Check: tables are
   normalized; corona, 22° halo and rainbow appear at the right angles.
4. Weather that wanders, presets, time, UI, names of the clouds. Check: pictures
   along a transition.
5. Web: 3D textures, controls, comparison with the desktop.
6. Documentation, format, measurements.

## Sources

Schneider 2015, 2022, 2023 (Horizon, Nubis) · Hillaire 2016 (Frostbite), 2020
(sky and atmosphere) · Wrenninge 2013 (Oz) · Webanck 2018 (Procedural
Cloudscapes: heights of the genera) · Jendersie, d'Eon 2023 (fit to Mie) ·
Sadeghi 2012 (rainbows) · Hong, Baranoski 2003 (halos) · WMO Cloud Atlas.

## 구현하면서 바뀐 것

- 한 층이 주인공이고 나머지는 그 틈에 놓인다(`mainLow/Mid/High`). 구름 밑면의 높이는 자리마다 다르다.
- 날씨가 바뀌면 새 하늘은 여러 곳에서 흩어져 시작한다. 한쪽부터 오면 부자연스럽다. 덩어리는 조각에서 모이고 조각으로 흩어진다.
- 마우스: 왼쪽 끌기 시점, 오른쪽 클릭은 그 자리의 이름(영문과 한글), 휠 화각, 가운데 버튼을 누르는 동안 시간 가속. 도움말은 UI의 버튼. 문자 키, F1, Shift는 쓰지 않는다.
- 시선은 태양을, 해가 지면 달을 부드럽게 따라간다. 달은 보름달로 고정한다. 위도는 서울. 땅 쪽을 보는 것을 막지 않는다.
- 책에 나온 변종과 현상은 날씨에서 자연스럽게 나올 수 있는 것만 넣는다. 비행기와 비행운은 가끔 지나간다.
- 바람은 화면이 아니라 하늘의 자리에 놓인다. 층의 높이를 단위로 하므로 모든 층에서 커서 아래의 구름이 밀린다. `--blow x0 y0 x1 y1`로 마우스 없이 재현한다. 마우스와의 연결은 뺐다.
- 폭풍 때는 탑 사이의 큰 적운에서도 소나기가 내린다. 무지개는 낮은 해가 그 비를 비출 때만 보인다.
