# 02 · Reaction-Diffusion

미색 종이 위 씨앗에서 Gray-Scott 무늬가 번져 화면을 채우고, 일출 색이 스며든 뒤, 소멸률을 올려 무늬가 사라지는 릴스.

- 사진: `sunrise_clean.jpg` (= `assets/sunrise_beach.jpg`에서 "ACH" 글자와 작은 흰 점을 주변 모래로 지운 버전)
- 매핑: 밝은 곳 → 점 (f=0.0367, k=0.0649), 어두운 곳 → 미로 (f=0.0545, k=0.062), 사이는 보간
- 시뮬레이션: 540×960 격자, 총 24,017 스텝, 씨앗 220개
- 영상: `rd_reel.mp4` — 1080×1920, 30fps, H.264, 20초, 무음

## 흐름

| 시간 | 내용 |
|---|---|
| 0–0.5s | 빈 종이 |
| 0.5–9.5s | 씨앗에서 무늬가 번짐 (흑백) |
| 9.5–12.5s | 일출 색이 스며듦 |
| 12.5–15s | 완성, 무늬가 천천히 꿈틀 |
| 15–19.5s | k를 +0.011 올려 무늬 소멸 (미로 → 점 → 사라짐) |
| 19.5–20s | 빈 종이 → 루프 |

## 다시 만들기

```
python rd_reel.py --preview   # 주요 장면 시트만 (~2분) → preview_reel_sheet.png
python rd_reel.py             # 전체 렌더 (~4분) → rd_reel.mp4
```

조절: `rd_reel.py` 위쪽의 `T`(구간 길이), `N_SEEDS`, `KILL_ADD`, `PAPER`/`INK` 색, `SHOW_TEXT`.

## 캡션

> 방정식 두 줄이 일출을 그렸다.
> 앨런 튜링이 생물의 무늬를 설명하려고 제안한 수학, 반응-확산.

다른 버전:
- 점, 줄무늬, 미로. 전부 같은 방정식에서 나왔어요. 밝기만 다를 뿐.
- 화학물질 두 개가 서로 먹고 먹히며 그린 해돋이 🌅

## 해시태그

```
#creativecoding #generativeart #reactiondiffusion #grayscott #turingpattern
#mathart #codeart #python #크리에이티브코딩 #제너레이티브아트 #일출 #바다
```
