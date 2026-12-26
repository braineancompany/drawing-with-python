# Drawing with Python — draw a cartoon car on a real photo with OpenCV

This is the code behind the **Drawing with Python** series on [Coding with Gemy](https://youtube.com/@codingwithgemy2571). Each demo draws something on a real photo, line by line, with Python and OpenCV. No image editor and no manual retouching: one script, and every stroke you see on screen is a line of code running.

▶️ Watch this demo: **https://youtube.com/shorts/HTwdb_ZhaRQ**

![cover](cover.jpg)

## What the script does

`table_car.py` draws a cartoon car on a photo of a wooden table:

* the outline is drawn stroke by stroke, the way a hand would draw it,
* the body, the windows, the tyres, the rims and the lights are painted with flood fill,
* a soft shadow is dropped under the car so it sits on the table,
* the camera slowly pushes in on the finished drawing,
* every frame is written to `out/draw/` and `ffmpeg` joins them into `out/car_only.mp4`.

## How the drawing works

1. **Perspective.** The car is described once in flat `900 x 460` coordinates. `cv2.getPerspectiveTransform` builds the matrix that maps that flat rectangle onto the table, so the drawing lies on the surface instead of looking pasted on.
2. **Hand tremor.** `shaky()` resamples every segment every ~7 px and adds a little Gaussian noise, so the lines never look printed.
3. **Strokes.** `stroke()` draws a polyline a few pixels at a time with `cv2.polylines`, one frame per step — that is the "someone is drawing" effect.
4. **Paint.** `flood()` draws the closed outline on its own empty image, flood fills it from a seed point with `cv2.floodFill`, keeps only the pixels inside the polygon (`cv2.fillPoly`, so colour can never leak out), then spreads the colour from the seed outwards using `cv2.distanceTransform`.
5. **Texture.** `compose()` multiplies the paint colour by the photo's own luminance, so the wood grain shows through the paint.
6. **Shadow.** `drop_shadow()` draws an ellipse, blurs it, and darkens the photo under the car.
7. **Frames.** Each frame is saved as a JPEG; the line of code that produced it is recorded in `out/draw/timeline.json`.
8. **Camera.** `camera_move()` does the slow push-in at the end.

## Run it

```bash
pip install -r requirements.txt
python3 table_car.py            # full render -> out/car_only.mp4
python3 table_car.py --preview  # a single frame -> out/preview.jpg
```

You also need `ffmpeg` on your PATH (the script calls it to join the frames).

### The photo

The script reads `photos/p41196013.jpg` (the table photo used in the video, by *fewmiracles* on Pexels). The photo is **not** included in this repository. Put any top-down photo of a table at that path, or change the `PHOTO` constant near the top of the script.

## Files

| File | What it is |
| --- | --- |
| `table_car.py` | the whole drawing — every line is one statement of the drawing |
| `demo.mp4` | the rendered demo, exactly as published |
| `cover.jpg` | the cover image used for the Short |
| `requirements.txt` | OpenCV + NumPy |

## عن السلسلة

سلسلة **Drawing with Python** على قناة Coding with Gemy: كل فيديو كود بايثون بيرسم حاجة على صورة حقيقية، خط خط، من غير مونتاج. الكود هنا هو نفسه اللي بيتنفذ في الفيديو، سطر بسطر — تقدر تنزّله، تغيّر الصورة، وتشغّله عندك.

## Credit

* Photo used in the demo: [fewmiracles](https://www.pexels.com/) on Pexels.
* Code: MIT, see `LICENSE`.

Made by **Coding with Gemy**.
