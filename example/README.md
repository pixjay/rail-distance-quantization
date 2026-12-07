# Replay the filmed train journey

This example reproduces the distance estimates for the forward pass in [the demonstration video](../train-demonstration.mp4). On November 19, 2026, the ESP32-C3 commanded step 3 for two seconds during session 2, repeat 2. The overhead camera measured **86.33 cm** of travel.

## Run the example

From this `example/` directory, run the following command with Python 3. It uses the standard library and works offline.

```sh
python3 replay.py
```

The script prints each model’s distance estimate, its signed error in centimetres, and its absolute percentage error against the camera. For this pass, Float32 estimates **117.60 cm**, or **31.27 cm farther** than the camera measurement (36.22%).

To check the predictions themselves, run the raw replay with a C++17 compiler available as `c++`. Keep the sibling [firmware directory](../firmware/c3_live_inference/) in place.

```sh
python3 replay.py --from-raw
```

This command compiles a temporary desktop program using the C3’s feature extractor and model weights. It rebuilds 52 features per half-second window and compares all five speed predictions with those recorded on the train. A successful replay of the supplied data prints this line before the distance table.

```text
6,479 acceleration samples, 104 windows, 520 predictions checked. Max difference 0 m/s.
```

## How the distances are calculated

| File | Role in the replay |
| --- | --- |
| [acceleration.csv](acceleration.csv) | Full Nano capture. The raw replay uses the sample sequence, sensor timestamp ticks, and three raw acceleration axes. |
| [predictions.csv](predictions.csv) | Window start and end times in microseconds and five C3 speed estimates in m/s. These are the inputs to the default replay. |
| [camera-reference.csv](camera-reference.csv) | Video frame timestamps (`pts`), aligned sensor time (`sensor_s`, seconds), and calibrated position of the yellow bar’s right edge (`mapped_x_m`, metres). |
| [replay.py](replay.py) | Scores the journey against the camera reference and optionally checks the raw replay. |
| [replay_models.cpp](replay_models.cpp) | Passes raw samples through the embedded feature extractor and five models on a desktop computer. |

The camera displacement is the median parked position at 48–52 s minus the median parked position at 8–12 s. For each model, the script scores the 34 half-second windows from 18 s up to 35 s. It clips negative speeds to zero for this forward pass, multiplies each speed by 0.5 s, and sums the distances. The raw replay checks all 104 windows, including those outside the scoring interval.

For results across both final test sessions, see the [individual journey results](../results/journeys.csv).
