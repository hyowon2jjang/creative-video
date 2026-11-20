# 01 · Triangles

반투명 삼각형이 검은 화면에서 하나씩 쌓여 사진을 99%까지 재현한 뒤, 랜덤 순서로 사라져 다시 검은 화면으로 돌아가는 릴스.

- 기법: Primitive art (hill climbing으로 삼각형 하나씩 최적화)
- 결과: 삼각형 4,266개 → 유사도 99.00% (`1 − 평균 픽셀 오차/255`, 180×320 작업 해상도 기준)
- 영상: `triangles_reel.mp4` — 1080×1920, 30fps, H.264, 17.5초, 무음

## 다시 만들기

```
python approximate.py 5000   # 삼각형 계산 (~4분) → triangles.npz
python render.py             # 영상 렌더 (~5분) → triangles_reel.mp4
```

연출 조절은 `render.py` 위쪽의 `T_INTRO / T_BUILD / T_HOLD / T_REMOVE / T_OUTRO`, `SHOW_TEXT`.

## 캡션

> 삼각형 9개면 92%.
> 99%까지는 4,266개.
> 마지막 1%가 제일 어렵다.

다른 버전:
- 4,266개의 삼각형으로 기억한 어느 가을 아침. 99%까지 닮아도, 결국 남는 건 없더라.
- 하나씩 쌓아서, 하나씩 지우기. 🔺
- 4,266 translucent triangles. 99% similar. Then gone.

## 해시태그

```
#creativecoding #generativeart #primitiveart #codeart #geometricart
#algorithmicart #python #크리에이티브코딩 #제너레이티브아트 #코딩아트 #가을 #호수
```

## 업로드 팁

- 커버: 99.00% 완성 프레임 (12.5~14초)
- 음악: 잔잔한 피아노/로파이, 14초쯤 사라지기 시작할 때 비트 전환
- 위치 태그: 사진 찍은 호숫가
