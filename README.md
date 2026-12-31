# Camera Effects Playground

**Runs on Windows, Linux and macOS.** The release download is for Windows; on Linux and macOS, build from source with `build_linux.sh` or `build_mac.sh`. macOS is untested.

## Easy setup (from the source code)

Download the source (**Code**, then **Download ZIP**) and unzip it. Then:

- **Windows:** double-click `setup.bat`.
- **Linux and macOS:** run `sh setup.sh`.

A small window offers **Start app**, **Build single program**, **Add shortcuts** and **Install / repair**. It installs what is needed, and asks before installing Python or other tools.

**2026 Jeff Molofee (NeHe)**

A real-time webcam effects application built with Python, PyQt6, OpenCV, and MediaPipe. All processing runs locally — no browser, no cloud, no external services.

---

## What's New

### v2.0.0

- **Added:** build scripts for Linux (`build_linux.sh`) and macOS (`build_mac.sh`). Windows is tested most; macOS is untested. The download is for Windows.
- The Windows build script is now `build_windows.bat` (was `build.bat`).
- The Windows camera driver setting is now used only on Windows.

## What's New in v1.3.0

- **Added: Doll Head** — replaces your head with a big-headed vinyl doll that blinks, looks around and talks along with you:
  - **Looks Like Me** (default) picks up your skin, eye, brow and hair colour and facial hair; or choose one of three preset dolls
  - **Face (Like Me)**: **Auto** (default) guesses a man's or woman's face for each person, or set Man or Woman yourself
  - **Head Size** slider

## What's New in v1.0.4

- **Added: Beauty (美颜)** — a Chinese-style face beauty filter, face-tracked and running locally:
  - **Style** presets: Natural, Pink-White 粉白 (default), Cool-White 冷白, Japanese Soft 日系
  - **Skin Smoothing** that keeps natural texture, **Whitening** with soft highlights (backs off on already-bright skin)
  - **Big Eyes** (with under-eye brightening), **Slim Face** (jaw, chin and nose), **Rosy Cheeks & Lips**, and **Soft Glow**
- **Changed: effects panel** — the left column was widened and the effect buttons now sit in **3 columns** (was 2) to make room for more effects
- **Changed: Effect Controls** — the control area now sizes itself to the effect with the most sliders, so every control is visible without scrolling; the window opens slightly larger by default

## What's New in v1.0.3

Halloween update — four new face-tracked / look effects:

- **Added: Zombie** — sickly green-grey skin, sunken eye sockets, rot patches and wounds that stay glued to your face, milky dead eyes, and blood from the corner of the mouth (Decay and Blood sliders)
- **Added: Skeleton** — bone-white skull face with eye sockets, nose cavity, teeth lines that follow your mouth, and optional Día de los Muertos flower decoration and glowing eyes
- **Added: Mummy** — bandage wrap over your face and head that follows head turns, leaves your eyes and ears clear, with a Grime slider
- **Added: Pro-Mist** — high-contrast, film-style black-and-white with highlight bloom and soft glow (Glow, Softness, and Black & White sliders)
- **Added: Vampire** (was "Vampire Teeth") — face-tracked fangs, glowing eyes, and bat wings; the wings now sit on the skull and follow head turns instead of floating off it
- **Changed:** Pro-Mist takes the place of Chromatic Aberration in the effects list
- **Removed:** Hologram

## What's New in v1.0.2

- **Added: Sid Eyes** — pushes the eyes outward toward the sides of the head via face landmarks, sloth-stare style, using a thin-plate-spline face warp
- **Improved: Hamster Eyes** — reworked with the same thin-plate-spline technique as Sid Eyes instead of the original constant-factor spherical bulge, for smoother, more natural eye enlargement with no ring artifacts
- **Fixed: frame backlog** — the capture thread now skips emitting a new frame while the previous one is still being processed, so a slow effect can no longer queue up a growing backlog and lag the feed

## What's New in v1.0.1

- **Hologram** — dual independent energy bands now sweep across the frame at random intervals and directions (previously only one band)
- **Hologram** — row-jitter now uses phase drift and random glitch bands for a more organic, non-repeating shimmer
- **Hologram** — Scan Speed slider minimum lowered to 0 so venetian blinds can be frozen completely
- **Added: Angry Eyes** — V-shaped brows + red eye tint driven by MediaPipe face landmarks
- **Added: Hamster Eyes** — comically enlarged eyes using spherical-bulge warp via face landmarks
- **Added: So Pretty** — glamour makeup overlay (blush, eyeliner, lip colour) via face landmarks
- **Added: X-Ray** — inverted bone-scan look with blue-white tint and unsharp-mask detail boost
- **Added: Blaze** — heat shimmer warp + fire palette (renamed from Infrared)
- **Added: Psychedelic** — per-pixel hue cycling driven by luminance, with animated offset
- **Added: Oil Painting** — real-time brush strokes via `cv2.xphoto.oilPainting`
- **Added: Radar** — phosphor-green sweep scope with fading trail and animated reticle
- **Added: Wave Distort** — whole-frame sloshing + rolling rotation warp
- **Removed: Dream/Bloom** — replaced by the more capable Blaze and Oil Painting effects

---

## Background

This project evolved through several iterations before reaching its current form.

It began as a **Java application**, exploring what was achievable with real-time webcam manipulation on the desktop. From there it became a **web-based app** using HTML, JavaScript, and WebRTC — portable, but limited by browser sandboxing and the lack of low-level media access.

The final version is a **native Python desktop application**, which struck the right balance between development speed, library ecosystem, and raw performance. The end result is something a non-technical user can launch with a double-click and get 30fps effects immediately.

The project was built alongside my kids, who contributed ideas, tested effects live on the webcam, and helped decide what made the cut. Favourites included TV Snow, Kaleidoscope, and the Rotating Cube.

---

## Features

- Automatic webcam detection with support for multiple camera devices
- **Background replacement** — Blur, Solid Color, and Custom Image modes powered by MediaPipe neural segmentation
- **32 real-time special effects** (plus None), each with adjustable parameters:
  - Angry Eyes, ASCII Art, Beauty (美颜), Blaze, Cartoon, Doll Head, Emboss
  - Glitch, Hamster Eyes, Kaleidoscope, Mirror (Horizontal & Vertical), Mummy
  - Neon Edge, Night Vision, Oil Painting, Pixelate, Pro-Mist
  - Psychedelic, Radar, Rotating Cube, Roto-Zoom, Sid Eyes
  - Skeleton, So Pretty, Thermal Camera, Twist/Spiral, TV Snow
  - Vampire, Vintage/Sepia, Water Push, Wave Distort, X-Ray, Zombie
- Effects and background modes are mutually exclusive — activating one automatically disables the other
- Snapshot output to PNG
- Video recording to AVI
- Dark-themed UI with clear visual feedback for active selections

---

## Requirements

- Python 3.8 or later
- Dependencies (installed automatically by `install.bat` — see below):

```bash
pip install opencv-python opencv-contrib-python numpy PyQt6 mediapipe
```

- The MediaPipe face landmarker model (`face_landmarker.task`) is not included in this repository due to file size. It is downloaded automatically from Google's MediaPipe storage the first time a face-landmark effect (Hamster Eyes, Angry Eyes, So Pretty, Sid Eyes, Vampire, Zombie, Skeleton, Mummy, Beauty, Doll Head) is activated, and saved next to `camera_effects.py` for all future runs.
- Doll Head also downloads MediaPipe's selfie segmentation model (`selfie_multiclass_256x256.tflite`) on first use, to read your hair colour and cover your own head
- Doll Head's **Auto** face choice downloads the [tinylens gender classifier](https://huggingface.co/tinylens/gender-classifier-small) (Apache-2.0) on first use; it guesses from appearance, so pick Man or Woman if it gets someone wrong

---

## Running the App

**Windows:** double-click `setup.bat` and press **Start app**. **Linux and macOS:** `sh setup.sh`.

**Any platform** — run from a terminal:

```bash
python camera_effects.py
```

---

## Project Structure

```
Camera Effects/
├── camera_effects.py        # Application entry point — UI, camera loop, compositing
├── effects_lib.py           # Effect functions and registry
├── face_landmarker.task     # MediaPipe face landmark model (not included in repo)
├── setup.bat / setup.sh     # Setup menu: install, start, build, shortcuts
├── requirements.txt         # Dependency reference
├── .gitignore
└── README.md
```

---

## Possible Future Improvements

- GPU-accelerated effects via OpenGL/GLSL shaders
- Effect chaining — apply multiple effects simultaneously
- Preset save/load for favourite configurations
- macOS and Linux testing (the PyQt6 stack should be portable with minor adjustments)

---

## Building from source

Run **`build_windows.bat`** (double-click it, or run it from a command prompt in this folder). It needs Python 3.11 or newer on the PATH; it sets up a local `.venv`, installs the requirements and PyInstaller, and builds `dist\CameraEffects.exe`.

Releases are made the same way: the GitHub **Release** workflow (`.github/workflows/release.yml`, run from the Actions tab with a version such as `v1.2.3`) runs `build_windows.bat`, then publishes `Camera-Effects-vX.Y.Z-windows-x64.zip` holding the program, `README.md`, `LICENSE` and `app_image.jpg`.

## Building on Linux and macOS

```bash
sh build_linux.sh   # Linux
sh build_mac.sh     # macOS
```

On Ubuntu, Debian and Mint the Linux scripts install the system packages they need (`sudo` asks for your password).

Needs Python 3.11+ with venv (Debian/Ubuntu: `sudo apt install python3-venv`). The program is written to `dist/`. Windows, Linux and macOS build files are included, but only Windows has been tested thoroughly. The release download is for Windows. On a Mac, get Python from Homebrew (`brew install python@3.12`).

## License

Licensed under the **GNU General Public License v3.0** (GPL-3.0). Free to use and change; if you share a modified version, you must share its source under the same license. See [LICENSE](LICENSE).

© 2026 Jeff Molofee

---

<p align="center">
  <img src="app_image.jpg" alt="Camera Effects Playground Screenshot" />
</p>

## Support

If you find this project useful, you can support my work on [Ko-fi](https://ko-fi.com/nehegl).

[![Support me on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/nehegl)
