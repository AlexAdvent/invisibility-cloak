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
3. **ROOM RECORDED / CHECK IT** then shows the recorded picture and waits. Anything
   pink in it has the cloth's colour; **CLOTH IN PICTURE?** means a big pink area,
   usually the cloth itself. Press **K** if the room is empty, or **B** to record again.
4. At **READY**, hold up the cloth: the yellow part disappears.

**Next time it starts where you left off.** The room picture you accept with **K**, and
a colour you keep with **K** after **C**, are saved in the `saved` folder (one folder
per camera: `saved/phone`, `saved/webcam0`). On the next start, **SAVED ROOM / CHECK
IT** shows last time's room straight away: press **K** to use it, or **B** to record it
again. Record it again if the camera, the furniture or the light has changed since:
**CAMERA MOVED? / PRESS B** appears when the camera no longer lines up with it.
Options on the command line (`--hue`, `--color`) win over the saved colour;
`--no-save` neither loads nor saves anything, and `--save-dir DIR` keeps it elsewhere.

Keep the laptop still. If you move it or the light changes, press **B** to record
the background again. **CAMERA MOVED / PRESS B** appears when the picture no longer
lines up with the recorded room.

| Key | Action |
| --- | --- |
| B | Record the room again |
| K | OK: accept the recorded room, or keep a measured colour |
| C | Measure the cloth colour: hold the cloth over the box, then check what turns pink |
| X | Cancel a measured colour and keep the old one |
| R | Start or stop a video of the effect |
| M | Show the mask, with colour sliders |
| Q / Esc | Quit |

Make sure nobody is in view while the room is recorded: anyone in that picture shows
through the cloth as a ghost. Keep the coloured side of the cloth towards the camera;
the pale back, or the cloth turned edge-on to the light, isn't detected.

## Record a video (Instagram Reels)

Press **R** to start recording and **R** again to stop. Each video is saved in the
`recordings` folder as an MP4 named by date and time, such as
`recordings/cloak-20261226-153012.mp4`.

- The video holds only the picture: none of the labels, hints or **REC** timer shown
  in the window.
- It is recorded at the camera's full resolution (up to 1920 pixels on the long side):
  with the phone upright that is **1080x1920**, the size Reels use. The window stays
  small so the effect stays fast.
- It plays at real speed at 30 frames a second, H.264, so it can be uploaded as it is.
- While the room or the cloth colour is being set, the video shows the plain camera
  picture, never the pink check.
- Quitting with **Q** while recording finishes the video too. Closing the console
  window instead can leave the file unplayable.

A minute of video is about 500 MB, because the laptop's encoder keeps the quality high;
Instagram compresses it on upload. To record somewhere else, use `--record-dir DIR`.

## Use a phone as the camera

The effect can read the live stream from a phone camera app such as IP Webcam (Android).

1. In IP Webcam, tap **Start server**. It shows an address such as `http://192.168.1.20:8080`.
2. Put the laptop on the same Wi-Fi as the phone, or connect it to the phone's hotspot.
3. Run it with that address (`/video` is added for you if you leave it off):

```
uv run invisibility-cloak --camera http://192.168.1.20:8080/video
```

or `start.bat --camera http://192.168.1.20:8080/video`. For everyday use, set the
address in `phone.bat` and double-click it: it also turns the picture upright. The
cloth colour comes from `saved/phone`, so measure it once with **C** and keep it with **K**.

A phone stream isn't mirrored (a webcam is, because it faces you); add `--mirror` to flip
it. In IP Webcam's video settings, set **White balance** to a fixed setting instead of
auto, so the colours don't shift when the cloth fills the picture.

**Portrait:** with the phone standing upright, IP Webcam still sends the picture on its
side. Add `--rotate 90` to turn it clockwise; if it comes out upside down, use
`--rotate 270` instead:

```
uv run invisibility-cloak --camera http://192.168.1.20:8080/video --rotate 90
```

The phone's picture is scaled down to fit `--width` x `--height` either way round
(640x480 by default, so a 16:9 phone gives 640x360, or 360x640 in portrait). Use
`--width 1280 --height 720` for a sharper picture at a lower frame rate. Old frames are
dropped, so the picture never falls behind. Keep the phone still on a stand, like the
laptop: if it moves, press **B**.

**Frame rate.** The effect itself takes about 11 ms a frame at 360x640, so the phone
sets the speed: IP Webcam sent 45 frames a second at 1920x1080 in a bright room. To keep
it high:

- Light the room well. In dim light the phone keeps its shutter open longer and sends
  fewer frames.
- Keep IP Webcam's **Video resolution** at 1920x1080 for Reels: videos are recorded
  at the phone's resolution. If you only want the live effect, 640x480 is lighter on
  Wi-Fi (each 1080p frame takes the laptop 6 ms to unpack, against 1 ms at 640x360).
- Set the **FPS limit** in IP Webcam to 30 or more, not lower.
- Close other programs that use the camera stream (such as the app's browser page).

When the laptop is on the phone's hotspot and IP Webcam shows only a `192.0.0.x`
address (the phone's mobile-data address), that address usually works too. The phone's
hotspot address, which `ipconfig` lists as the Wi-Fi **Default Gateway**, is the more
direct one.

## Clean-up the effect does for you

- **Small spots are ignored.** Skin and wood that match the cloth colour show up as
  small spots, while the cloth is one large shape. Spots under 2% of the picture are
  dropped (`--min-spot 2`; `--min-spot 0` keeps them all; raise it if specks remain,
  lower it if a far-away cloth disappears).
- **Lighting is matched.** The room picture is brightened or darkened, per colour, to
  match the live picture around the cloth, so a camera's auto exposure and white
  balance don't leave a lighter or darker patch.
- **Camera movement is noticed.** If the picture shifts against the recorded room for
  about 1.5 seconds, it shows **CAMERA MOVED / PRESS B**.

## Tuning

The quickest fix is **C**: it measures the cloth in the current light and camera, then
tints pink everything the new colour would make vanish. Press **K** to keep it (the
matching options are printed so you can reuse them), **C** to measure again, or **X** to
keep the old colour. If the desk or your skin turns pink too, measure again with the
cloth filling the box, in the light you will use.

Only one colour can vanish. Dark borders or patterns on the cloth stay visible: black
and grey can't be keyed without also removing shadows, hair and dark clothes. A plain,
matte cloth in one bright colour works best; green suits most rooms because skin and
wood are never green.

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

Other options: `--camera 1` (or a phone stream URL), `--rotate 90`, `--countdown 10`,
`--samples 30`, `--mirror` / `--no-mirror`, `--min-spot 3`, `--record-dir DIR`, `--save-dir DIR`,
`--no-save`, `--color red` (the original video's red felt).

## Tests

```
uv run python -m unittest discover -s tests -v
uv run invisibility-cloak --self-test
```
