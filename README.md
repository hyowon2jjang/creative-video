# creative-video

Short vertical videos (Instagram Reels, 1080×1920, 30 fps) made with Python and a bit of math.
Each folder is one piece: its script, the final video, preview images, and a `NOTES.md`
(written in Korean) explaining how it was made.

| # | Piece | Technique | Video |
|---|---|---|---|
| 00 | **Intro** | 742 balls pour into a circle and become the profile picture (a W), with sound generated from the simulation: every collision becomes a click, over a synthesized pad that resolves when the picture completes | [`00_intro/intro_reel.mp4`](00_intro/intro_reel.mp4) |
| 01 | **Triangles** | Primitive art: 4,266 semi-transparent triangles are hill-climbed one by one until the image is 99% similar to the photo, then removed in random order | [`01_triangles/triangles_reel.mp4`](01_triangles/triangles_reel.mp4) |
| 02 | **Coke can** | Gray-Scott reaction-diffusion where the pattern *is* the image: photo brightness picks the feed/kill rates (holes → maze → dots → blank), then the kill rate rises and the can dissolves | [`02_coke_can/can_reel.mp4`](02_coke_can/can_reel.mp4) |
| 03 | **sunrise.txt** | ASCII art of a sunrise time-lapse: decode-in, grid resolution climbing 12 → 96 columns as the sun rises, then a glitch scramble-out | [`03_ascii/ascii_reel.mp4`](03_ascii/ascii_reel.mp4) |
| 04 | **Rain on glass** | Fully procedural, no photo: droplet simulation (merging, stick-slip sliding, trails wiping the fog) rendered as tiny lenses refracting a night-street bokeh, as a seamless 25 s loop | [`04_rain/rain_reel.mp4`](04_rain/rain_reel.mp4) |
| 05 | **Balls → Old Town** | 15,500 balls pour from swaying nozzles (numba position-based dynamics). The motion is simulated first, then each ball is colored by where it comes to rest in a photo of Old Montreal, so the picture assembles itself as the pile grows; then the floor opens and it drains | [`05_balls/balls_reel.mp4`](05_balls/balls_reel.mp4) |
| 07 | **Moon mosaic** | The Apollo 11 photo rebuilt from 9 NASA moon-phase photos, unedited. An adaptive quadtree starts with 16 big moons and keeps splitting the worst-matching square into four until there are 9,001; every split rings a generated "ting" (pitch from tile size and brightness). Ends by zooming back into four-by-four moons, so it loops | [`07_moon_mosaic/moon_mosaic_reel.mp4`](07_moon_mosaic/moon_mosaic_reel.mp4) |

`_archive_reaction_diffusion/` is an earlier, abandoned Gray-Scott attempt kept for reference.
`03_ascii/drafts/` holds the experiments that led to the final ASCII piece.
`profile/` makes the account's profile picture (a W made of balls) as a still image.

## Running

```
pip install -r requirements.txt
python 04_rain/rain.py --test     # most scripts have a quick preview / test flag; see each NOTES.md
```

- Scripts pipe raw frames into the ffmpeg binary bundled with `imageio-ffmpeg`.
- The ASCII and text overlays use Windows fonts (`C:/Windows/Fonts/consola*.ttf`). Change the path on other systems.
- Photos in `assets/` are my own, except `assets/moon/`: the moon-phase photos and the Apollo 11
  photo (AS11-40-5875) are NASA images in the public domain.

## Credits

Two source files are **not included** because they belong to other people:

- `assets/sunrise_timelapse.mp4` is the sunrise time-lapse used in **03** (originally titled
  「일출 일몰 풍경 타임랩스」 by photographer **박흥식 (Park Heung-sik)**). The ASCII video is derived
  from it, and all rights to the original footage belong to the photographer.
- `assets/download.jpeg` is a photo of a crushed Coca-Cola can found online and used in **02**.
  The Coca-Cola logo is a trademark of The Coca-Cola Company.

To re-run 02 or 03, supply your own file at the same path.
