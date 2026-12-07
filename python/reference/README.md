# Video reference scripts

These scripts preserve the video-processing methods used to measure train position independently of the accelerometer models. The review scripts refer to the original footage and session files.

## Files

| Python file | Purpose |
| --- | --- |
| [frozen-feature-decoder-r02.py](frozen-feature-decoder-r02.py) | Tracks the yellow feature using the fixed color and shape rules for the shifted camera view. Returns its location and tracking status. |
| [review-source.py](review-source.py) | Extracts the yellow feature and LED signal from video frames, identifies pulse edges, and reviews their alignment with sensor events. |
| [native-review-source.py](native-review-source.py) | Maps the tracked feature to a calibrated track position at native video frame times and writes the camera-reference measurements. |
| [selected-hysteresis-source.py](selected-hysteresis-source.py) | Tests LED pulse detection using separate on and off thresholds and evaluates the resulting video-to-sensor alignment. |
