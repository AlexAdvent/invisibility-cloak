# Invisibility Cloak (yellow cloth)

A live webcam effect: the yellow cloth is replaced with a saved
picture of the empty room, so it looks see-through. Adapted from
[chrisoh-zip/invisibility-cloak](https://github.com/chrisoh-zip/invisibility-cloak),
which was built for red felt.

## Run

```
uv run invisibility-cloak
```

or double-click `start.bat`.

1. During the 7-second countdown, step out of view **with the cloth**.
2. Stay out while **KEEP ROOM EMPTY** shows (it records the background).
3. At **READY**, come back and hold up the cloth: the yellow part disappears.

Keep the laptop still. If you move it or the light changes, press **B** to record
the background again.

| Key | Action |
| --- | --- |
| B | Record the background again |
| M | Show the mask, with colour sliders |
| Q / Esc | Quit |

## Tuning

Only the **yellow** part is keyed. The grey herringbone ends stay visible, because
grey can't be told apart from shadows and clothing.

The default key is hue 15-35, saturation 60 or more, brightness 60 or more. It was
measured live on the laptop webcam: where the room light washes the cloth out, its
saturation drops to 72-96, while the white wall, skin, the dark jacket and the grey
cloth ends all stay under 40.

**Light wooden furniture is also picked up at 60** (it has the cloth's hue at
saturation 60-100). While it stays still it is harmless: it is replaced by the
background picture of itself. In the room with the wooden desk, keep the desk out of
the shot or raise the cut-off:

```
uv run invisibility-cloak --sat-min 90
```

To tune live, press **M** and move the sliders. White in the mask means "replace".
When you close the mask, the console prints the matching options.

- Holes in the cloth: lower `Sat min` or `Val min`. Even, bright lighting helps most.
- Desk, skin or a wall disappearing: raise `Sat min`.

The cloth vanishes only where the camera saw the empty room. Leave the view
completely until **READY**, and press **B** (and leave again) after moving the camera.

This webcam runs at 30 FPS at 640x480 (the default) but only 10 FPS at 1280x720
(`--width 1280 --height 720`).

Other options: `--camera 1`, `--countdown 10`, `--samples 30`, `--no-mirror`,
`--color red` (the original video's red felt).

## Tests

```
uv run python -m unittest discover -s tests -v
uv run invisibility-cloak --self-test
```
