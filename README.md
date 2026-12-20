# Pickleball ranker

Film a doubles session with one phone. Get a ranking of who earned the points.

A phone web page records the court and uploads as you play. Afterwards a computer finds every
rally, works out who hit what and how each rally ended, and scores each player. A leaderboard
averages each player's last five sessions.

**Status: early.** The whole flow runs and the detector is trained, but nobody has tried it on a real
match yet. The rally accuracy figures below come from simulated rallies.

## How scoring works

| Event | Credit |
| --- | --- |
| Your team wins the rally | +1 |
| You hit the winning shot | +1 more |
| You made the error that ended it | −1 |

A session score is total credit divided by rallies played. Rallies whose ending the camera missed
count for nobody until someone rules on them on the results page.

## How it works

1. **Register.** Each player agrees to being filmed, then turns a circle in front of the camera.
   Players are matched by clothing, never by face.
2. **Mark the court.** Tap its four corners. That maps the picture to positions on the court.
3. **Record.** Video uploads in 10-second pieces. If the connection drops, pieces wait and retry.
4. **Process.** One YOLO model, trained on pickleball footage, finds the ball and paddles. A stock
   one finds the players. ByteTrack follows the players. Sharp changes in the ball's path are sorted
   into hits and bounces, and those into rallies.
5. **Check.** Unclear rallies are listed with a short clip and one-tap rulings. Wrong names can be
   fixed there too.

## Set up

You need Python 3.11 or newer. An NVIDIA GPU is strongly recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
```

### Train the detector

Training uses the
[pickleball-trainingv5](https://platform.ultralytics.com/ironanchor/datasets/pickleball-trainingv5)
dataset. Set `ULTRALYTICS_API_KEY` to a key from your Ultralytics account, then run:

```powershell
python training/prepare_dataset.py
python training/train_detector.py
```

You can also skip the key: export the dataset as NDJSON from its page and pass `--ndjson <file>` to
the first script. The image links in an export expire after 7 days.

Training needs about 9 GB of GPU memory and takes a few hours on an RTX 3060. If it gets
interrupted, carry on with `--resume runs/detector/weights/last.pt`. The result is saved as
`weights/pickleball.pt`. Without it the app uses only the stock model, which finds people well but
often misses the ball.

The trained model also learns players, but the app ignores those. All its footage is from one court,
and it got much worse at recognising people anywhere else.

### Run it

```powershell
pickleball serve
```

Open <http://localhost:8000>. Phones only allow camera access over HTTPS, so to use one, either pass
`--cert` and `--key`, or put a private tunnel in front. With [Tailscale](https://tailscale.com) that
is `tailscale serve --bg 8000`.

**Don't expose the server to the internet.** It has no login, so anyone who can reach it can watch
the recordings.

To analyse a video you already have, give the court corners in pixels, in the order near-left,
near-right, far-right, far-left:

```powershell
pickleball analyse match.mp4 --corners 210,980 1710,980 1240,420 680,420
```

### Where to put the phone

- Behind one baseline and centred, about 3 m up.
- As far back as you can. In simulation, 8 m behind the baseline clearly beat standing close with a
  wide lens, because players behind the near baseline stay in the picture.
- 60 fps if the phone offers it.
- Plugged in, with the page left open.

## How accurate is it?

### Finding the ball, paddles and players

Measured on 1,034 pictures from a clip kept out of training, with the app's own settings:

| | Found with the trained model | Found with the stock model alone |
| --- | --- | --- |
| Ball | 98% (400 of 409) | 82% |
| Paddle | 77% (710 of 926) | 31% |
| Player | not used | 98% (1,023 of 1,047) |

A ball counts as found if it's marked within about one ball width. The trained model also marked 33
balls that aren't in the labels. Most of the ones we looked at were real balls the labels had missed.

**Expect worse on your court.** This clip shows the same court and cameras as the training footage, so
it says nothing about other courts or a camera behind the baseline.

### Naming players

Two recordings of about 53 seconds each, made from the held-out clip, were run through the app with
the players registered from a different clip. The right name was on 84% of player time in one and 93%
in the other. Each mostly showed only two of the four registered players.

Every wrong name looked as confident as a right one, so check the pictures on the results page. These
two recordings were also used to improve the matching, so expect somewhat worse on new footage.

### Scoring rallies

Measured on 150 simulated rallies per row, none of them used for tuning:

| Conditions | Right winner | Wrong winner | No winner, or rally missed |
| --- | --- | --- | --- |
| Good view, 60 fps | 90% | 5% | 5% |
| Good view, 30 fps | 78% | 12% | 10% |
| 60 fps, shaky detections | 72% | 8% | 20% |
| 60 fps, camera closer, some play out of view | 78% | 10% | 12% |

Two warnings:

- Real matches will be harder. The simulator has no spin, air drag or players blocking the ball.
- Only 8 of the 52 wrong winners were flagged for checking, so expect some wrong results that look
  confident.

Processing time depends on the GPU. An RTX 3060 gets through about 47 frames a second of 1080p video,
so an hour recorded at 60 fps takes roughly 75 minutes, or half that at 30 fps.

## Known limits

- **The dataset doesn't match the camera position.** It shows one court, filmed on two days by the
  same two sideline cameras. The app films from behind the baseline. Labelling a few hundred frames
  of your own footage will probably help more than any other change.
- **The dataset's own test score is too generous.** The same clips appear in its train and test
  sets. `prepare_dataset.py` holds out whole clips instead.
- **Shot types come from hand-set rules.** Nobody has labelled shot types yet. A trained classifier
  can replace `RuleClassifier` in `shots.py`.
- **Similar outfits get mixed up.** Matching uses clothing colour, so distinct shirts help.
- **Not built:** pose estimation, kitchen faults, cloud storage, logins, more than one camera.

## Development

```powershell
pytest
ruff check src training tests
```

| Path | What's there |
| --- | --- |
| `src/pickleball/` | Detection, rally logic, scoring and the server |
| `web/` | The phone page, with no build step |
| `training/` | Dataset preparation and detector training |
| `tests/` | Tests, including scoring against simulated rallies |

The dataset page shows no licence, so its images aren't included here. Detection uses
[Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0 unless you buy a
commercial licence. Check that before building a closed product on this.
