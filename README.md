# ClearAir

Clears fog and smog from live video with classical image processing. It runs on an ordinary CPU, with no GPU and no trained model.

![Before and after on a real foggy road](docs/screenshot.png)

It works with a webcam, a video, a photo, or an IP camera or drone stream. Drag the divider to compare before and after, switch to the haze map, change settings while it runs, and record the result.

## Run it

**Windows:** double-click `run.bat`. The first run installs what it needs. You need [Python](https://www.python.org/downloads/) 3.10 or newer.

**Any system:**

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip
.venv/bin/python -m clearair                   # add a file, camera number or rtsp:// address to open it
```

Try it with `samples/foggy-road.mp4`. Snapshots and recordings go to `Videos/ClearAir` in your home folder.

## How it works

Haze follows `I = J * t + A * (1 - t)`. `I` is what the camera sees, `J` the clear scene, `A` the haze colour and `t` how much light gets through.

1. **Haze colour.** `A` is read from the densest haze in a 320-pixel copy of the frame. Grey-white is treated as fog and yellow-brown as smog.
2. **Haze map.** The Dark Channel Prior estimates `t`. Sky and areas with no detail get a gentler correction.
3. **Steady over time.** The map is blended with the previous frame where the picture is still. A scene cut resets it.
4. **Sharp edges.** A fast guided filter brings the small map back to full size along the real edges.
5. **Recovery.** The model is solved for `J`. `A` follows uneven light, such as a sky brighter than the horizon. In smog, the leftover yellow cast is moved to neutral grey.
6. **Finish.** Brightness lift, CLAHE on luma, mild sharpening and limited colour gain in dense haze. Noise is reduced before step 5, because recovery amplifies it.

## Results

**Speed**, median time per frame on a 4-core cloud CPU:

| Resolution | ClearAir | Classic Dark Channel Prior |
|---|---|---|
| 854 x 480 | 17 ms (60 fps) | 23 ms (44 fps) |
| 1280 x 720 | 20 ms (50 fps) | 61 ms (16 fps) |
| 1920 x 1080 | 45 ms (22 fps) | 150 ms (7 fps) |

**Quality**, PSNR in dB / SSIM, higher is better. These are 20 outdoor [DIODE](https://diode-dataset.org/) photos with laser-measured depth. Fog and smog were added with the haze model above, and the percentage is the light lost at the median depth. Settings were tuned on other DIODE scenes.

| Method | fog 50% | fog 75% | smog 50% | smog 75% |
|---|---|---|---|---|
| No processing | 10.15 / 0.616 | 7.49 / 0.466 | 12.44 / 0.654 | 9.79 / 0.504 |
| Histogram equalisation | 11.52 / 0.595 | 10.45 / 0.508 | 12.30 / 0.603 | 11.25 / 0.521 |
| CLAHE | 10.96 / 0.634 | 8.43 / 0.529 | 12.49 / 0.664 | 10.26 / 0.565 |
| Dark Channel Prior (classic) | 16.58 / 0.744 | 13.68 / 0.614 | 16.28 / 0.745 | 14.28 / 0.624 |
| ClearAir, haze removal only | 14.71 / 0.714 | 10.98 / 0.594 | 15.84 / 0.729 | 12.72 / 0.618 |
| ClearAir, default look | 13.77 / 0.678 | 10.89 / 0.585 | 14.39 / 0.696 | 12.39 / 0.614 |

The classic Dark Channel Prior scores highest here. ClearAir gives up some of that score for speed and for a gentler correction, which avoids dark bands and colour blotches in real fog. Its default look scores lower than haze removal alone because it changes brightness and contrast on purpose.

**Flicker** was measured on six real foggy clips as the average jump in brightness between frames. ClearAir was steadier than the classic method on four and less steady on two, both with a moving camera.

Reproduce with `python evaluate.py --diode FOLDER`, `python evaluate.py --pairs HAZY CLEAR` and `python benchmark.py clip.mp4`.

## Limits

- It strengthens detail the camera captured. It cannot show what the haze hid completely.
- Heavily compressed video shows blocks in dense haze, because they are amplified along with the detail.
- Smog was tested on photos with added smog. The real footage tested was fog.
- Lamps at night produce glow that this haze model does not describe, so night results are weaker.
- It is a viewing aid, not a safety system for driving or flying.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

## Credits

- Dark Channel Prior: He, Sun and Tang, CVPR 2009. Guided filter: He, Sun and Tang, 2013.
- `samples/foggy-road.mp4` and the screenshot come from [HazeBench](https://zenodo.org/records/14954622) by Hussain et al., CC BY 4.0. The screenshot shows it processed.
- DIODE: Vasiljevic et al., 2019.
