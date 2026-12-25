# Three ID switches (MOT17-11, with camera motion correction)

## 1. Track expired (ID 13 -> 29, frames 166 -> 307)
![switch 6](switches/06.jpg)
The man was hidden and unmatched for 140 frames. max_age is 60, so ID 13 was deleted.
Next step: compare appearance, so an old ID can be recovered after a long gap.

## 2. Drift, then wrong match (ID 30 -> 35, frames 427 -> 447)
![switch 8](switches/08.jpg)
With no detection, the predicted box drifted. The track then matched boxes that barely
overlapped her, and was too far off when she was detected again.
Next step: require more overlap after a track has been missing.

## 3. Duplicate tracks (ID 55 -> 57, frames 875 -> 876)
![switch 27](switches/27.jpg)
Two tracks sit on one distant person and take turns matching him.
Next step: remove the younger of two tracks that overlap heavily.