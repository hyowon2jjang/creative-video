# 03 · ASCII Sunrise

실제 일출 타임랩스를 글자로 바꾼 릴스. 검은 화면에서 큰 글자 몇 개로 해독되어 나타나고,
해가 오를수록 격자가 12칸 → 96칸으로 촘촘해지다가, 마지막에 기호로 깨지며 사라진다.

- 원본: `assets/sunrise_timelapse.mp4` (원래 이름 「일출 일몰 풍경 타임랩스 박흥식 작가」) 31.58–40.2초
  - **박흥식 작가의 영상 (워터마크 있음) — 업로드 전 허락 / 출처 표기**
- 해를 추적해서 가로 가운데 고정, 세로는 바다가 아래에 오도록 고정 크롭 (163×290), 70% 속도
- 밝기 → 글자 ` .:-=+*#%@`, 색은 픽셀 색조 유지, Consolas Bold
- 영상: `ascii_reel.mp4` — 1080×1920, 30fps, H.264, 13.1초, 무음

## 흐름

| 시간 | 내용 |
|---|---|
| 0–0.3s | 검은 화면 |
| 0.3–1.5s | 12칸 격자, 기호가 깜빡이다 밝은 곳부터 고정 (해독) |
| 1.5–9s | 12 → 18 → 24 → 36 → 48 → 72 → 96칸, 바뀔 때마다 짧게 재해독 |
| 9–11.1s | 96칸, 해·구름·빛 기둥 |
| 11.1–12.6s | 어두운 글자부터 기호로 깨지며 사라짐, 해가 마지막 |
| 12.6–13.1s | 검은 화면 → 루프 |

위쪽 텍스트: `> sunrise.txt` / `96x91 · 8,529 chars` (실제로 그린 글자 수)

## 다시 만들기

```
python ascii_reel.py --preview   # 장면 시트 (preview_reel_sheet.png)
python ascii_reel.py             # 전체 렌더 (~1분)
```

## 제목 / 캡션

> **sunrise.txt**
> 12 characters wide → 96. The sun shows up somewhere around 36.
> 🎞 Original time-lapse: 박흥식 작가

## 해시태그

```
#asciiart #creativecoding #generativeart #codeart #sunrise
#textart #timelapse #python #glitchart #terminal
#아스키아트 #크리에이티브코딩 #일출
```

## 파일

- `ascii_reel.py` — 최종 영상
- `drafts/clip_ascii.py` — 해상도 고정 버전 (`sunrise_clip_reel.mp4`)
- `drafts/sunrise.py` — 사진에 해를 합성한 첫 시도 (`sunrise_reel.mp4`, 채택 안 함)
- `drafts/ascii_preview.py` — 사진별 아스키 비교
- `drafts/preview_*.png` — 중간 미리보기들
