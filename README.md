# Estimating train travel from onboard acceleration

John Henry · ECE 508, Internet of Things · Fall 2026

Can a microcontroller estimate how far a rail vehicle has traveled using vibration and acceleration alone? The Nano 33 IoT sampled three-axis acceleration. The ESP32-C3 received the readings over MQTT, ran five versions of a speed model and sent timed infrared commands to the two train motors. An overhead camera independently measured how far the train traveled.

I directed the project, built the train, wired the ESP32-C3 infrared transmitter, and was present for every physical experiment. OpenAI GPT models through Codex contributed substantially to the experimental design, software, analysis, and writing. The [AI assistance and project effort disclosure](AI-DISCLOSURE.md) describes our respective roles, the documented timeline, and the assumptions behind a solo-work estimate.

## Submission guide

| Artifact | What to look for |
| --- | --- |
| [Train demonstration · 32 seconds](train-demonstration.mp4) | An annotated view of the onboard hardware, one forward pass at normal speed, and its measured and estimated distances. |
| [Final paper · PDF](final-report.pdf) | The use case, architecture, data flow, model training, quantization, results and limitations. |
| [Breadboard layout and electrical schematic](hardware/ir-transmitter-layout.pdf) · [Corrected breadboard photo](hardware/wiredup.jpg) · [Train photograph](hardware/complete-train.png) | The C3 infrared driver design and the instrumented train. The [hardware notes](hardware/README.md) explain the bench correction and what the photograph shows. |
| [Nano sketch](firmware/mqtt_recorder/mqtt_recorder.ino) · [ESP32-C3 sketch](firmware/c3_live_inference/c3_live_inference.ino) · [Software guide](software.md) | The two firmware entry points, embedded model assets, Python acquisition and analysis programs, and dependency versions. |
| [Group results](results/group-models.csv) · [Individual journeys](results/journeys.csv) | All 23 fixed variants across two amended final groups. The individual-journey file identifies the run used in the demonstration. |

## Reproduce the filmed journey

The [example README](example/README.md) explains the input files, scoring windows, and expected output.

Clone the repository and run the replay from its root directory. The replay uses only the Python 3 standard library and runs offline.

```bash
git clone https://github.com/pixjay/rail-distance-quantization.git
cd rail-distance-quantization
python3 example/replay.py
```

For the complete path from accelerometer counts through the five embedded models, use the following command on a system with a C++17 compiler named `c++` (for example, Linux or WSL). It compiles a temporary desktop adapter, reads the original 6,479 samples, rebuilds the 52 features per window, and compares all 520 predictions against the C3 recording.

```bash
python3 example/replay.py --from-raw
```

The clip shows session 2, step 3, repeat 2 on November 19, 2026. The motion footage is the continuous 40–59 s excerpt of `2026-11-19 16-46-08.mp4`, displayed at normal speed. The C3 sent its timed STOP after two seconds. The right edge of the wide yellow bar is the tracked point. The ruler comes from the fixed checker crossings along the level track.

The [camera reference](example/camera-reference.csv) gives marker position in metres and aligned sensor time. Subtracting the median position at 8–12 s from the median at 48–52 s gives **86.33 cm**. Integrating the positive part of the [recorded C3 Float32 speed](example/predictions.csv) over 34 half-second windows from 18–35 s gives **117.60 cm**, an overestimate of **31.27 cm (36.22%)**. The [raw acceleration CSV](example/acceleration.csv) covers the full capture, including calibration and parked intervals.

Across all 18 moving journeys and four parked controls, none of the 23 fixed variants met the 10% mean journey-error target in both groups. Float32 mean absolute relative journey error was **33.04%** in group 1 and **21.37%** in group 2. The paper describes the repeat-capture amendments and the uncertainty introduced by cable loading.
