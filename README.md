# Astral Age: A Star Magic Pilot

[![make.fun](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/amber-marten-53/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/amber-marten-53/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

A 60-second vertical pilot for an 80s New Age space-magic fantasy series. Everything is made by `generate.py`: eight painted-by-code shots, their slow push-in, and a 60-second synth soundtrack. No stock footage, samples, fonts, logos, or borrowed characters.

The hooded traveller, the chrome temple, the light serpent, the crystal city, and the sigils are original to this program.

## Entry

Running `main.py` (Python 3.13, standard library only) copies the judge's still sheet to `/output/entry.png`:

```sh
python3 main.py
```

`keyframes.jpg` is that sheet, made from `video.mp4` with the exact ffmpeg commands in the bounty rules. `video.mp4` is 1080x1920, H.264 + AAC, 60.0 s, 12 MB.

## Rebuild the video

`generate.py` needs Python 3, numpy, and ffmpeg. On a fresh machine:

```sh
pip install numpy
python3 generate.py
```

It writes the eight PNG shots, `soundtrack.wav`, and `video.mp4` into the output directory (default `/tmp/astral`), then makes the sheet with ffmpeg. Rendering is deterministic: same code, same video.

## License

MIT — see [LICENSE](LICENSE).
