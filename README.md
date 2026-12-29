# Head tracking for games, with an ordinary webcam

Turn your head a little and the view in the game turns a lot, while your eyes stay on the screen.
Works with games that support **TrackIR** or **FreeTrack** (most flight and driving sims), and can
move the mouse for games that don't. Free, runs entirely on your computer, and nothing to wear.

**How tested is it?** By one person, on one Windows 11 laptop (Intel Core Ultra 7, built-in camera), where it's quick
and steady. What a game receives matches what opentrack sends, but it hasn't been tried in many games, on other
webcams, or by many people. If it does or doesn't work for you, an issue saying so is a real help.

## Install

You need 64-bit Windows 10 or 11 on an Intel or AMD processor, a webcam, and about 700 MB of disk space.

1. **Code**, then **Download ZIP**. Right-click the zip and **Extract All**.
2. Double-click **Install.cmd** in the new folder. Windows may warn that it doesn't know who made it: **More info**,
   then **Run anyway**. (It's a short script. You can read it first, with `install.ps1`, in Notepad.)
3. It takes a few minutes and puts a **Head tracking** shortcut on your Desktop. It doesn't need administrator rights.
   Everything goes in a `headtrack` folder in your user folder, apart from the shortcut and two registry entries for your
   user, which are how games find a head tracker.

To remove it, open a terminal in the folder you extracted and run `.\Install.cmd uninstall`.

## Use it

1. Double-click **Head tracking** on the Desktop.
2. First time only: look at the middle of the screen and hold still, then turn your head slowly
   until the dots are green (**Enter** if you've gone as far as you comfortably can). It takes about
   10 seconds to learn your face, and remembers it.
3. Try it in the pretend cockpit on the right of the window, then start the game. Start this first:
   some games look for a tracker only once.

**Ctrl+Alt+C** makes wherever you're looking 'straight ahead'. **Ctrl+Alt+P** pauses. Both work inside a game.
In the window, **+** and **-** make the view calmer or quicker, **R** learns your face again (new glasses, a beard,
a different room), and **V** switches to the next camera.

Light on your face helps more than anything else. A lamp in front of you is good, a window behind you is bad.

**Kerbal Space Program** has TrackIR support built in, switched off by default: turn it on in its settings
(or `TRACKIR_ENABLED = True` in `settings.cfg`, and `activeIVA = True` there for the cockpit view).

**Sky Rogue** has no head tracking of its own, so there is a small mod for it here. It turns the camera with your head, in the
cockpit and behind the plane, and you fly as usual. Close the game, open a terminal in the folder you extracted, and run:

```
& "$HOME\headtrack\.venv\Scripts\python.exe" games\sky_rogue.py
```

It adds [BepInEx](https://github.com/BepInEx/BepInEx), a mod loader, and changes none of the game's own files. The same line with
` uninstall` on the end takes it all out again. One person has flown with it, for over an hour, and it worked well.

**Games with neither:** setting `output` to `mouse` moves the mouse with your head. That can only work where moving the mouse
turns the view. Where the mouse steers, as in Sky Rogue, your head steers the plane.

Settings are in `config.json` in the `headtrack` folder, most of them picked up as soon as it's saved:

| Setting | Meaning |
|---|---|
| `output` | `trackir` (also FreeTrack), `mouse`, or `opentrack` (UDP port 4242, for opentrack's own curves) |
| `yaw`, `pitch`, `roll` | `[35, 150]`: turning your head 35 degrees turns the view 150. Gentle near the middle, steeper further out. A minus on the second number reverses it |
| `move` | `[12, 25]`: leaning 12 cm moves the view 25 cm |
| `steady` | 0 is quickest, 20 is calmest, 4 is the default. Each step adds about 8 ms of delay; above 10 the view also takes longer to settle when you stop |
| `mouse_per_degree` | for `mouse`, which starts paused so that it doesn't grab the desktop's pointer |
| `camera` | part of a camera's name, or `null` for the first one (restart after changing) |
| `wide` | how many degrees your camera sees from side to side: about 70 for most laptops, 78 to 90 for many USB webcams. If it's wrong, turns come out a little too big or small (restart, then **R**) |
| `device` | `NPU`, `GPU` (Intel's) or `CPU` (restart after changing). A computer without an NPU uses the CPU |

If something goes wrong, `headtrack.log` in that folder usually says why.

## Cameras, light and faces

- **Cameras:** it asks for 30 pictures a second, as near 1280 across as the camera has, in any format Windows can read.
  Slower cameras work, with more delay. The choice was tested on made-up lists of what cameras offer, and on one real camera.
- **Dim light:** many webcams quietly slow down to brighten the picture. This one's setting for that is turned off while the
  tracker runs and put back afterwards. The same goes for a setting that favours the face over the room, if your face comes out dark.
- **Skin tones:** nobody with darker skin has tried this yet. On a rendered head recoloured to match the
  [Monk scale](https://skintone.google), it found and followed the face at every tone tried, but was shakier on darker ones:

  | Monk tone | Mean error, good light | Shake when still | Mean error, dimmer | Shake, dimmer |
  |---|---|---|---|---|
  | 3 | 1.4 degrees | 0.18 | 1.5 | 0.23 |
  | 6 | 1.6 | 0.33 | 1.8 | 0.33 |
  | 8 | 1.5 | 0.34 | 1.8 | 0.50 |
  | 10 | 1.6 | 0.44 | 2.2 | 0.68 |

  More light on the face makes up part of the difference, and so does turning `steady` up. A recoloured scan is a
  stand-in, not a person, so if you try it, please say how it goes.

## How it works

1. **Camera** (`camera.py`): the newest picture only, never a queue of old ones.
2. **Two networks** (`face.py`), on the NPU if there is one: MediaPipe's 468 face landmarks, read four ways and
   averaged, and opentrack's newest head-pose network. They know faces in general, so for one person
   they are a few degrees out. They start the tracking, check it, and carry it when the skin is hard to see.
3. **Skin matching** (`skin.py`): while you look around the first time, it keeps about 20 views of your
   face and solves for all their angles together (bundle adjustment). After that each picture is matched
   to the nearest views to a fraction of a pixel: freckles, brows, nostrils. It needs detail, so it
   counts for less the further away you sit (`Tracker.trust`).
4. **Calming** (`motion.py`): the view glides towards your head, slowly when it is about as close as the
   camera's shake could explain and quickly when it is further off. It learns how big the shake is, because that
   depends on the light. Pictures are about 40 ms old when they arrive, so it aims a little ahead, but only as far
   as the last two steps agree on, and less when the head is slowing. A glide can't pass the point it is heading
   for, so the view can't run past your head and snap back unless that small look-ahead is wrong.
5. **Output** (`output.py`): the same shared memory opentrack uses, read by its TrackIR and FreeTrack libraries.

What the first look around does *not* give it is the truth. Nothing tells it your real angles: the dots go by the
networks' guess, which is a few degrees out. It is there to collect your face from many sides. One rigid head has
to explain every picture at once, and that pins the angles down relative to each other far better than any single
guess. The one true thing it gets from you is "this is straight ahead". A steady error in scale is left over, and
doesn't matter here, because the view turns several times further than your head anyway.

## Measured (December 2026, one laptop)

| | This | opentrack's newest network alone |
|---|---|---|
| Rendered head at laptop distance (about 220 px wide), mean error | **1.0 and 1.1 degrees** | 2.8 and 3.9 |
| Ten real people, small in the picture (about 85 px), mean error | 3.2 degrees (better on 6) | 3.3 |

- **Not measured: the error on a real face at laptop distance.** The first row is a rigid scan with no expressions
  and flatters skin matching. The second is too small for skin matching to be used at all, so it is a tie
  between networks. Four of the ten were used while tuning. One, whose face is
  only 60 px wide, was lost in 29 of 192 pictures here and none there.
- Time per picture: 4 ms on the NPU, 5 ms on the same laptop's processor. Older processors will take longer.
- Calming, on a real run (105 seconds, good light; `tests/tune_motion.py <movement.npy>`), scored on the
  view after the curve, all delays included. Snap-backs are more than a degree, per minute of turning:

  | | Snap-backs | Unevenness in a turn | Lag |
  |---|---|---|---|
  | No filter | 6 | 159 degrees a second | 70 ms |
  | One Euro filter, a speed-weighted average | 0 | 131 | 108 ms |
  | This, `steady` 4 / 10 / 20 | 0 / 0 / 0 | 33 / 23 / 32 | 93 / 140 / 217 ms |

  With made-up movement and a dim room's shake (0.4 degrees), `steady` 4 snaps back 6 times a minute, 7 and up twice.
  Unevenness rises again past 10 because it counts being slow to settle; tremble keeps falling, by about 45% from 10 to 20.

Traps, each of which looked fine until it was measured:

- Fixing the shutter by hand gives a steady 30 a second of **black pictures** on this camera.
- On the NPU, a batch of four pictures returns one right answer and three wrong ones, with no error
  (OpenVINO 2026.5.1). Send them one at a time; it's as fast.
- Tuning on four people made this look better than opentrack. Three new people showed it was worse, which is
  how the distance rule and the loss of tracking past 60 degrees were found.
- The first motion filter was fitted to a clean rendered face. On a real one in a dim room the shake was twice
  as big, it took that for movement, and predicting ahead made it several times *worse* than no filter.
- The second one was fitted to made-up shake of 0.4 degrees, and passed. In good light the real shake was 0.1. It held
  still for a tenth of a second at the start of each turn, let go with too high a speed, ran past and **snapped back**,
  41 times in 70 seconds, while the readings themselves hardly ever stepped back. The score only looked at shake and lag, so it
  never showed. Score a filter on a recording (`movement.npy`), and count the times it goes the wrong way.
- Windows stamps some cameras' pictures on a 16 ms clock: 32, 32, ... 48 ms apart when they are really 33.3 (`motion.Clock`).

To repeat them: `tests/test_solver.py` (pytest, anywhere); `tests/render_clips.py` (seeds: look1 1, look2 2,
sweep 3, 330 frames each; a tone and a light level after that), then `tests/replay.py`, `tests/app_windows.py` and
`tests/output_windows.py` on Windows; `tests/people.py` for real people.

## Privacy

Nothing is sent anywhere. The program uses the internet only while it's being installed. (One library it uses, OpenVINO,
reports to Google Analytics each time a program loads it. That's switched off here, in `face.py`, and tested.)

Pictures are used in memory and dropped. The one thing kept is `profile.npz` in the `headtrack` folder, which
**contains small pictures of your face**, so think before you share it. `movement.npy` beside it holds the last ten
minutes of angles (your head's and the view's) and timings, with no pictures, for tuning. Uninstalling offers to delete both.

## Licence and thanks

MIT (`LICENSE`), except one file from MediaPipe. This stands on [opentrack](https://github.com/opentrack/opentrack),
whose game libraries and head-pose network it downloads, and on Google's
[MediaPipe](https://github.com/google-ai-edge/mediapipe) and [YuNet](https://github.com/opencv/opencv_zoo):
see `licenses/README.md`. If you want many trackers, games and settings in one program, use opentrack.

TrackIR is NaturalPoint's trademark, and this project has no connection with them. Written by Hunter Jay and Claude.
