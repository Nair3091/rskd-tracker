# Keeping the ID: tracking from a moving camera

Upload a clip of up to 20 s and get it back with a box and an ID on each person.

## Run
    docker compose up --build
Open http://localhost:8080. A sample clip is in `samples/`.

## API
    curl -F file=@samples/MOT17-02-FRCNN-raw.webm localhost:8080/track   # returns job_id
    curl localhost:8080/track/JOB_ID                                     # progress, then tracks
    curl localhost:8080/health

## How it works
YOLOv8n (ONNX, CPU) finds people. The tracker corrects for camera motion, predicts each
box with a Kalman filter, matches by IoU with the Hungarian solver, and starts or ends tracks.

## Results
Public FRCNN detections. Tuned on MOT17-02 and 05, tested on 09 and 11.
Measured on a Ryzen 7 6800H laptop, 16 GB RAM, CPU only.

| Version | Sequence | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|
| Baseline | still (09) | 50.00 | 61.59 | 55.27 | 16 |
| Baseline | moving (11) | 51.35 | 58.91 | 55.73 | 69 |
| With camera motion correction | still (09) | 50.01 | 61.59 | 55.27 | 16 |
| With camera motion correction | moving (11) | 55.98 | 63.03 | 57.27 | 41 |

IDF1 and ID switches matter most here: they show whether a target keeps its identity,
while MOTA is dominated by missed and false detections.

## Reproduce the scores
    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    mkdir -p data && cd data
    wget https://motchallenge.net/data/MOT17Labels.zip && unzip -q MOT17Labels.zip -d MOT17Labels
    for s in 02 05 09 11; do wget https://motchallenge.net/sequenceVideos/MOT17-$s-FRCNN-raw.webm; done
    git clone https://github.com/JonathonLuiten/TrackEval.git && cd ..
    python run_tracker.py 09 11 && python evaluate.py baseline 09 11
    python run_tracker.py --cmc 09 11 && python evaluate.py cmc 09 11

## One decision and its cost
I chose camera motion correction because the problem is a moving camera. On sequence 11
it cut ID switches from 69 to 41. It costs extra optical-flow work per frame, and on the
still tuning sequence 02 IDF1 fell slightly (44.64 to 44.15).

## What still fails
- A lost track is kept for 2 s in the app (60 frames in the scores). A target hidden longer
  gets a new ID.
- Within that time the predicted box can drift, so the old ID may still be lost.
- Two tracks can sit on one person and take turns, so the ID flickers.

Examples: [docs/id_switches.md](docs/id_switches.md)

## Credits
YOLOv8n from Ultralytics (AGPL-3.0). TrackEval for scoring. FilterPy, SciPy, OpenCV,
ONNX Runtime and FastAPI. Sample clip from MOTChallenge (CC BY-NC-SA 3.0).