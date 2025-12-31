# lck-vision

Analysis of LCK (League of Legends) games from the stream video, using computer vision (OpenCV).

Pro games are not available on Riot's public API, so if you want position stats (heatmaps, jungler pathing, teamfights...) you have to get them directly from the video. That's what this project does: it reads the minimap of the LCK broadcast frame by frame and finds where each player is.

Tested on **T1 vs Gen.G, game 1, LCK 2025 (regular season)**, YouTube VOD in 720p.

![tracking](docs/img/tracking.gif)

*40 seconds around the dragon fight (16:45), sped up x4. Blue = T1, red = Gen.G.*

## How it works

### 1. The broadcast layout

The LCK broadcast always has the same overlay, so I just wrote down the coordinates of the minimap (yellow) and of the 10 player portraits (blue / red) for a 1280x720 video. For another resolution the rectangles are scaled (`Layout.scaled`), the video just needs to be 16:9.

![layout](docs/img/layout.jpg)

### 2. The portraits = the starting templates

Instead of training a model to recognize ~170 champions, I take the portraits shown on the sides of the screen at a moment when everyone is alive. That directly gives the 10 right images, in the order top / jungle / mid / adc / support.

![portraits](docs/img/portraits.png)

(the numbers in the bottom left are the level, they stay in the template but it's not a big problem)

### 3. Template matching on the minimap

Each portrait is resized to the size of a minimap icon (11 to 13 px, several sizes are tested) with a round mask, then we run `cv2.matchTemplate` (`TM_CCOEFF_NORMED`) on the minimap.

Problems I ran into:
- icons touching the edge of the minimap were not found → padding of the minimap before matching
- two players could be detected at the same place → players are assigned from best score to worst, and a position that is taken is no longer available for the next ones
- at first my round mask was too small (radius - 2 px), on an 11 px icon it only compared ~30 pixels and matched anything on the map. With the full circle it's much better
- false positives on empty areas of the map → see step 4
- it was slow (~9 min for a game), the 10 `matchTemplate` calls now run in parallel with a `ThreadPoolExecutor` (OpenCV releases the GIL)

### 4. A "clean" minimap with the median

If you take the median of the minimap over the whole game (one frame every 15 s), the champions disappear because they move all the time, and only the map is left. On the left a frame, on the right the median:

![clean minimap](docs/img/clean_minimap.jpg)

Then, a champion can only be where the frame is different from this background. That removes a good part of the false positives.

### 5. Learning the real minimap icons

The HUD portrait and the minimap icon are not the same image (skin, blur, the colored ring around it...). For Keria the score was around 0.66, so just above the threshold, and looking at the detections one out of two was on empty terrain.

So there is a first quick pass (1 frame every 10 s) with the portraits, I keep the 40 most confident detections of each player and take the median of the 15x15 px patches around them. That gives the icon as it is really shown on the minimap, with the ring. Top row the portraits, bottom row the learned icons:

![icons](docs/img/icons.png)

```bash
python -m lckvision icons data/game.mp4 --ref 600   # -> output/icons.png
```

With these icons the scores are much more clear-cut: real detections are above 0.8 and false ones between 0.55 and 0.7, so I could raise the threshold to 0.72.

### 6. The camera rectangle

The white camera rectangle often goes over the icons and lowers the score. I remove it before matching: white pixels forming a line of at least 15 px (horizontal and vertical morphological opening) are erased with `cv2.inpaint`. At first I removed all white pixels but that also erased parts of the icons.

Result on two frames (blue circles = T1, red = Gen.G):

![detection](docs/img/detection.jpg)

Still not perfect: on the right the red "adc" circle in the center is on a ward, and the blue mid on the left is right next to the base, I'm not sure it's correct.

### 7. Tracking

- we take 1 frame per second
- frames that are not in game (draft, replays, shots of the venue) are skipped by looking at the amount of "lane" (beige) and walls (black) in the minimap
- when icons overlap (teamfights) players often swapped from one second to the next, so we give a small bonus (+0.1) to the score near the position from the previous second
- a player we were already tracking is kept with a lower threshold (0.62 instead of 0.72) if they are less than 12 px from their previous position. That keeps half-hidden icons during fights without lowering the threshold everywhere
- everything is saved in a CSV: `t, game_time, team, role, x, y, score`
- during `report`, outlier positions are removed with a rolling median (5 detections per player), then gaps of up to 3 s are filled by linear interpolation

### Does it work?

Before, I measured quality by checking if a player was still at the same place one second before or after, and I got 95 %. But that doesn't catch a false positive that stays stuck on an empty spot of the map, which was exactly Keria's problem. So this time I checked random detections by hand (learned icon next to the detected patch):

| version | detections / frame | correct by eye |
|---|---|---|
| portraits, threshold 0.62 | 8.8 | 27 to 33 out of 48 (~60 %) |
| learned icons + camera removed | 7.0 | 51 to 55 out of 60 (~88 %) |

There are fewer detections per frame but more good ones: about 6.2 real detections per frame against 5.3 before. The remaining errors are mostly Doran's icon (very dark) matching on walls.

On the test game (1720 in-game frames): ~40 s to learn the icons and ~50 s for tracking on my Mac.

## Results

### Heatmaps per player

Blue = T1 (Doran, Oner, Faker, Gumayusi, Keria), red = Gen.G (Kiin, Canyon, Chovy, Ruler, Duro).

![heatmaps](docs/img/heatmaps_players.png)

You can clearly see the roles: Kiin in top lane, both mids in the center, Canyon in his jungle. Doran has a big spot in the bottom right: I thought it was an error but looking at the VOD around 18 min both toplaners really went bot (dragon side). Keria is only seen 19 % of the time (often hidden under Gumayusi's icon or someone else's), so his heatmap should be taken with a grain of salt.

### Heatmaps per team and per game phase

![teams](docs/img/heatmaps_teams.png)

Split into 3 phases (0-14 min, 14-25 min, after 25 min):

![phases](docs/img/heatmaps_phases.png)

During laning phase it's pretty symmetric. After 25 min, Gen.G mostly plays in T1's jungle on the top side, and T1 stays mostly on its side of the river.

### Jungler pathing

The start of the game, from 1:30 (camps spawn) to 3:30. Oner (blue) starts at the bottom of his jungle and goes up towards top, Canyon (red) does the same on his side.

![jungle](docs/img/jungle_paths.png)

### Jungler presence near lanes

For each second of the first 14 minutes, I check if the jungler is within 12 % of the map from a lane (bases excluded):

![jungle presence](docs/img/jungle_presence.png)

Both junglers are mostly around mid, but mid goes through the middle of both jungles so it's a bit inflated. Oner is on the bot side a bit more often than Canyon.

### Time spent per zone

The map is split into simple zones (bases, lanes, river, jungles) with rules on x and y, see `zones.py`.

![zones](docs/img/zones.png)

The zones are pretty rough: "mid" is the whole diagonal, so after laning phase a lot of players end up in it (both ADCs ~30 %). Junglers spend 54 % of the time in their own jungle.

### Stats per player

In `output/report/players.csv` (and `summary.json`):
- `seen`: % of frames where the player is detected
- `distance`: distance traveled in % of the map width per minute (jumps of more than 6 % in 1 s like recalls are ignored)
- `enemy_half`: % of time in the other team's half of the map
- `teammate`: average distance to the closest teammate (in % of the map)

| player | seen | distance | enemy_half | teammate |
|---|---|---|---|---|
| Doran (top) | 75 | 98.6 | 14 | 35.3 |
| Oner (jungle) | 69 | 110.5 | 8 | 22.8 |
| Faker (mid) | 69 | 101.6 | 8 | 27.2 |
| Gumayusi (adc) | 78 | 108.5 | 17 | 28.4 |
| Keria (support) | 19 | 103.3 | 31 | 24.8 |
| Kiin (top) | 76 | 101.0 | 58 | 38.5 |
| Canyon (jungle) | 68 | 109.6 | 23 | 19.0 |
| Chovy (mid) | 88 | 97.3 | 56 | 27.5 |
| Ruler (adc) | 83 | 111.6 | 45 | 19.6 |
| Duro (support) | 89 | 122.4 | 46 | 19.8 |

The most visible one is `enemy_half`: Gen.G's laners spend about half the game in T1's half, T1's spend less than 20 % on Gen.G's side. Toplaners are the most isolated (~35-40 % of the map from the closest teammate), which makes sense.

### Teamfights

A fight = at least 4 players within a 12% radius of the minimap, with at least 2 players from each team. Detections less than 6 s apart are grouped and I only keep fights of at least 4 s. The zone is the one at the moment with the most players.

![fights](docs/img/fights.png)

| start | duration (s) | players seen | zone |
|---|---|---|---|
| 05:05 | 7 | 4 | river |
| 14:08 | 6 | 4 | river |
| 16:48 | 4 | 5 | red jungle |
| 18:24 | 5 | 4 | river |
| 20:53 | 4 | 5 | blue jungle |
| 26:41 | 4 | 6 | river |

I checked each fight in the VOD: 05:05 is a bot skirmish with the junglers, 16:48 the dragon fight (which ends in Gen.G's jungle next to the pit), 26:41 a fight in T1's jungle on the top side. With the old version I had 8 fights, but some of them came from false positives, and the dragon fight was found longer (16 s). Fight durations are still underestimated because during big fights the icons overlap.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You need an LCK VOD locally (I downloaded it with `yt-dlp`, it's not in the repo).

## Usage

```bash
# 1. clean minimap (median), saved in output/minimap.png
python -m lckvision background data/game.mp4

# 2. minimap icons: --ref = a moment where the 10 portraits are visible
python -m lckvision icons data/game.mp4 --ref 600

# 3. tracking: --game-start = time in the video where the timer is at 0:00
python -m lckvision track data/game.mp4 --game-start 339

# 4. graphs, stats and summary.json in output/report
python -m lckvision report output/raw.csv

# check detection on one frame
python -m lckvision frame data/game.mp4 900
```

The README images:

```bash
PYTHONPATH=. python scripts/make_figures.py data/game.mp4 600 docs/img 900 1200
PYTHONPATH=. python scripts/make_gif.py data/game.mp4 output/raw.csv 1325 1365 docs/img/tracking.gif
```

The graphs come from the `report` command.

## Tests

```bash
pytest
```

The tests use generated fake minimaps (no need for the video).

## Limitations

- it only works on the LCK 2025 overlay, if the overlay changes `layout.py` has to be redone
- in big teamfights the icons overlap and players are often missing, especially supports
- portraits change when a player is dead (gray), so `--ref` has to be chosen carefully
- dark icons (Doran) still sometimes match on walls
- icons are learned for one game, `icons` has to be run again for each video
- no detection of kills / objectives, it would need OCR on the scoreboard

## TODO

- [ ] OCR of the timer to find `--game-start` automatically
- [ ] read kills and gold from the scoreboard
- [ ] compare several games of the same team
- [ ] try a small CNN instead of template matching

## Structure

```
lckvision/
  layout.py      LCK overlay coordinates
  video.py       frame reading
  portraits.py   portrait extraction
  minimap.py     champion detection on the minimap
  icons.py       learned minimap icons
  background.py  clean minimap (median)
  tracker.py     tracking over the whole video + smoothing + interpolation
  zones.py       map zones
  stats.py       per-player stats, jungler presence
  fights.py      teamfight detection
  report.py      graphs
  draw.py        drawing detections
  cli.py
tests/
scripts/
docs/img/
```
