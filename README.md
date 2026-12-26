# rskd-tracker: keeping the ID from a moving camera

Upload a clip of up to 20 s and get it back with a box and an ID on each person.

## Run
```bash
docker compose up --build
```
Open http://localhost:8080. A sample clip is in `samples/`.

## API
```bash
curl -F file=@samples/MOT17-02-FRCNN-raw.webm localhost:8080/track   # returns job_id
curl localhost:8080/track/JOB_ID     # progress, then video link and tracks
curl localhost:8080/health           # version and readiness
```

## How it works
nginx gateway → FastAPI service → YOLOv8n (ONNX, CPU) → tracker.
The tracker corrects for camera motion, predicts each box with a Kalman filter, matches
by IoU with the Hungarian algorithm, and starts or ends tracks.

## Results
Public FRCNN detections. Tuned on MOT17-02 and 05, tested on 09 and 11
([split](SEQUENCES.md)). Ryzen 7 6800H laptop, 16 GB RAM, CPU only.

| Version | Sequence | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|
| Baseline | still (09) | 50.00 | 61.59 | 55.27 | 16 |
| Baseline | moving (11) | 51.35 | 58.91 | 55.73 | 69 |
| With camera motion correction | still (09) | 50.01 | 61.59 | 55.27 | 16 |
| With camera motion correction | moving (11) | 55.98 | 63.03 | 57.27 | 41 |

IDF1 and ID switches matter most: they show whether a target keeps its identity.
MOTA is dominated by missed and false detections.

## Reproduce
Tested with Python 3.14, in bash.
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
mkdir -p data && cd data
wget https://motchallenge.net/data/MOT17Labels.zip && unzip -q MOT17Labels.zip -d MOT17Labels
for s in 09 11; do wget https://motchallenge.net/sequenceVideos/MOT17-$s-FRCNN-raw.webm; done
git clone https://github.com/JonathonLuiten/TrackEval.git && cd ..
python run_tracker.py 09 11 && python evaluate.py baseline 09 11
python run_tracker.py --cmc 09 11 && python evaluate.py cmc 09 11
```
Unit test: `pip install pytest && python -m pytest -q`

## One decision and its cost
I chose camera motion correction because the problem is a moving camera. On sequence 11
it cut ID switches from 69 to 41. It costs about 7 ms per frame, and on the still tuning
sequence 02 IDF1 fell slightly (44.64 to 44.15).

## What still fails
- A target hidden longer than the track is kept (2 s in the app, 60 frames in the scores)
  gets a new ID.
- While detections are missing, the predicted box can drift and match the wrong one.
- Two tracks can sit on one person, so the ID flickers.
- The scores use public detections, so they do not measure the YOLOv8n pipeline.
- Jobs are held in memory and lost on restart.

Examples: [three ID switches](docs/id_switches.md)

## Credits
YOLOv8n from Ultralytics (AGPL-3.0), TrackEval, FilterPy, SciPy, OpenCV, ONNX Runtime
and FastAPI. Sample clip from MOTChallenge (CC BY-NC-SA 3.0).
The code was written with Claude (AI); I ran, tested and measured it on my machine.