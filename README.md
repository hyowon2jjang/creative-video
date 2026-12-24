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
| 08 | **Mirrors** | A space telescope with 18 hexagonal mirrors starts out seeing 18 blurry copies of a nebula. The copies are aligned one by one, then brought into focus. They are combined as a power mean, so every bright star shows up 18 times until they stack into the exact photo. Clicks, servo whirs and tings are generated per mirror | [`08_mirrors/mirrors_reel.mp4`](08_mirrors/mirrors_reel.mp4) |
| 09 | **Venus flower** | A line between Earth and Venus every 4 days for 8 years (real Kepler orbits, Dec 2026 to Dec 2034): 731 lines draw a five-petal flower, because 8 Earth years are almost exactly 13 Venus years. Opens on a close-up of Earth, pulls back to the inner solar system, and dives back into Earth to loop. Every line plays a marimba note, higher when the planets are closer | [`09_venus_flower/venus_reel.mp4`](09_venus_flower/venus_reel.mp4) |
| 10 | **Jupiter + Saturn** | Planet pairs, part 2: a line between Jupiter and Saturn every month for 59 years (real Kepler orbits). Jupiter laps Saturn every 19.9 years, about a third of the way round, so the great conjunctions of 2040, 2060 and 2080 mark out a triangle. Each line plays a marimba note and a bell rings at each meeting | [`10_jupiter_saturn/jupiter_saturn_reel.mp4`](10_jupiter_saturn/jupiter_saturn_reel.mp4) |
| 11 | **Geminids** | Where shooting stars come from. Asteroid 3200 Phaethon (JPL orbit, shown in 3-D) sheds dust at each pass of the Sun, and the dust spreads into a stream that Earth flies through every December. The camera dives into Earth on 14 Dec 2026 and the meteor shower pours out of Gemini. Time is sped up and the dust spread exaggerated. Every meteor rings a "ting" | [`11_geminids/geminids_reel.mp4`](11_geminids/geminids_reel.mp4) |
| 12 | **Earths in the Sun** | How many Earths fit inside the Sun? Earths pour into a see-through Sun, to scale (109 Earths wide), until it is full. Stacked as tightly as balls go (face-centred cubic), exactly 932,433 fit, against 1.3 million by volume. All of them are rendered in 3-D, drawing only the visible ones each frame. The Sun is procedural (noise plasma + Worley granulation, limb darkening, corona), not a photo | [`12_earths_in_sun/earths_in_sun_reel.mp4`](12_earths_in_sun/earths_in_sun_reel.mp4) |
| 13 | **Planets between Earth and the Moon** | Do all seven planets fit between Earth and the Moon? They slide into line to scale (mean diameters), but Neptune jams: surface to surface, the gap at the Moon's average distance is 3,700 km too short. The Moon drifts out to its farthest point and they fit with 17,400 km to spare, which is true about half of every month. Planets fly back out as the camera dives into Earth to loop | [`13_planets_fit/planets_fit_reel.mp4`](13_planets_fit/planets_fit_reel.mp4) |
| 14 | **What if Earth stood still?** | Earth is pinned to the centre and the planets are traced as seen from it (real Kepler orbits, paths to scale). Every time Earth and a planet pass each other, the path makes a loop: Venus draws 5 in 8 years, Jupiter 11 in 12, Saturn 28 in 29. These are the retrograde loops that puzzled astronomers for centuries. The pitch of each marimba note comes from the planet's distance | [`14_earth_stands_still/earth_stands_still_reel.mp4`](14_earth_stands_still/earth_stands_still_reel.mp4) |
| 15 | **What if Earth sped up?** | Seen from a still Earth the Moon goes in circles. Earth is then sped up from 0 to its real 30 km/s: the circles stretch into loops (the Moon really goes backwards), the loops vanish once Earth passes the Moon's 1 km/s, and the path flattens into waves. Zoomed out to a year, the Moon's path round the Sun is a slightly wobbly circle that never loops. Real speeds and distances, Moon's orbit drawn as a circle | [`15_moon_path/moon_path_reel.mp4`](15_moon_path/moon_path_reel.mp4) |
| 16 | **What if Venus stood still?** | The companion to 14, with Venus pinned to the centre (real Kepler orbits, paths to scale). Earth draws a five-petal flower in 8 years, the same one Venus draws for us, turned by 180°. Mercury weaves 14 loops inside it, then the camera pulls back to Jupiter's 17 and Saturn's 47. The pitch of each marimba note comes from the planet's distance | [`16_venus_stands_still/venus_stands_still_reel.mp4`](16_venus_stands_still/venus_stands_still_reel.mp4) |
| 17 | **Christmas Eve supermoon** | The Moon's path round Earth from Jan 2018 to Dec 2026, with the Sun held still (straight down), so every full Moon lands at the top. Distances come from the JPL DE421 ephemeris via skyfield, with the differences exaggerated. Each full Moon leaves a dot, and the 24 Dec 2026 dot (356,738 km) falls almost exactly on the Jan 2018 one. Then it is compared with the year's farthest full Moon at true relative size, and ends on a card with when and where to look | [`17_supermoon/supermoon_reel.mp4`](17_supermoon/supermoon_reel.mp4) |
| 18 | **Analemma** | What if you photographed the Sun at noon every day for a year? This plots the Sun's position at 12:00 IST in New Delhi for each day of 2027 (JPL ephemeris, true angles, the Sun drawn at true size). The dots draw a figure 8, then Ottawa's lower 8 slides in beside it. It opens with the morning Sun climbing and a shutter click at noon | [`18_analemma/analemma_reel.mp4`](18_analemma/analemma_reel.mp4) |
| 19 | **Star trails** | What if you left your camera open all night? Trails of 3,187 real stars (ESA Hipparcos, to magnitude 5.6, coloured by B-V) on the night of 23 Dec 2026, through a stereographic lens. New Delhi looking north gives tilted circles around Polaris, the equator looking east gives stars rising straight up, and the North Pole looking up gives perfect circles through 24 hours of polar night. A marimba note plays as each bright star crosses the meridian or rises | [`19_star_trails/star_trails_reel.mp4`](19_star_trails/star_trails_reel.mp4) |

`_archive_reaction_diffusion/` is an earlier, abandoned Gray-Scott attempt kept for reference.
`03_ascii/drafts/` holds the experiments that led to the final ASCII piece.
`profile/` makes the account's profile picture (a W made of balls) as a still image.

## Running

```
pip install -r requirements.txt
python 04_rain/rain.py --test     # most scripts have a quick preview / test flag; see each NOTES.md
```

- Scripts pipe raw frames into the ffmpeg binary bundled with `imageio-ffmpeg`.
- 17 and 18 use `skyfield`, which downloads NASA JPL's `de421.bsp` ephemeris (17 MB) on first run; it is not committed.
- The ASCII and text overlays use Windows fonts (`C:/Windows/Fonts/consola*.ttf`). Change the path on other systems.
- Photos in `assets/` are my own, except `assets/moon/`: the moon-phase photos and the Apollo 11
  photo (AS11-40-5875) are NASA images in the public domain. `assets/cat_head_nebula.jpg` (used in
  **08**) is a NASA / ESA Hubble image. `assets/Sun.jpg` (SDO), `assets/Earth.jpg` (Blue Marble) and
  `assets/Venus.jpg` (Magellan radar map), used in **09**, are NASA images.
  `assets/Jupiter.jpg` (NASA / ESA Hubble, 2017) and `assets/Saturn.jpg` (NASA Cassini, PIA06193),
  used in **10**, are NASA images. `assets/Mercury.jpg` (MESSENGER, PIA15162), `assets/Mars.jpg`
  (Viking, PIA00407), `assets/Uranus.jpg` (Voyager 2, PIA18182) and `assets/Neptune.jpg`
  (Voyager 2, PIA01492), used in **13**, are NASA images.
- `19_star_trails/hip_bright.tsv` is the Hipparcos main catalogue (ESA, 1997; VizieR I/239)
  cut to stars brighter than magnitude 5.6.

## Credits

Two source files are **not included** because they belong to other people:

- `assets/sunrise_timelapse.mp4` is the sunrise time-lapse used in **03** (originally titled
  「일출 일몰 풍경 타임랩스」 by photographer **박흥식 (Park Heung-sik)**). The ASCII video is derived
  from it, and all rights to the original footage belong to the photographer.
- `assets/download.jpeg` is a photo of a crushed Coca-Cola can found online and used in **02**.
  The Coca-Cola logo is a trademark of The Coca-Cola Company.

To re-run 02 or 03, supply your own file at the same path.
