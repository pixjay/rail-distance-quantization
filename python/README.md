# Python tools for the train experiment

These programs ran on the host computer. They coordinated train passes, recorded the Nano’s acceleration and the ESP32-C3’s speed predictions over MQTT, and compared model estimates with distances measured from overhead video.

## Folder indexes

| Folder | Contents |
| --- | --- |
| [tools](tools/README.md) | Broker setup, board control, capture sessions, and final review. |
| [analysis](analysis/README.md) | Sensor decoding, camera calibration, model training, quantization, and scoring. |
| [reference](reference/README.md) | Archived methods for tracking the yellow bar and synchronizing camera and sensor time. |
| [infra](infra/README.md) | Mosquitto broker configuration and topic permissions. |

## Replay a recorded pass

From this `python/` directory, run the following command with Python 3. It uses the supplied recordings and the Python standard library, so you can try it offline without setting up the train or broker.

```sh
python3 ../example/replay.py
```

For the filmed pass, the camera measured **86.33 cm** and the C3’s Float32 predictions gave **117.60 cm**. The [example guide](../example/README.md) explains the scoring and how to regenerate all five models’ predictions from raw accelerometer samples.

## Follow a run from capture to score

| Stage | Where to start | What the code does |
| --- | --- | --- |
| Set up MQTT | [Compose configuration](compose.yaml), [Mosquitto configuration](infra/mosquitto/mosquitto.conf), [account setup](tools/setup_mqtt.py) | Configures the broker used by the Nano, C3 and host. Each installation needs its own credentials. |
| Record a session | [Batch runner](tools/collect_final_test_r16.py), [single-capture coordinator](tools/capture_final_test_r16.py), [packet decoder](analysis/mqtt_protocol.py) | The runner prompts the operator to position the train and requests timed motion from the C3. The coordinator collects the Nano packets and C3 predictions while OBS records the session separately. |
| Measure the camera reference | [Clock alignment](analysis/align_optical_sync.py), [marker tracking and review](reference/review-source.py), [camera mapping](reference/native-review-source.py) | Optical pulses align video frames to sensor time. The tracked edge of the yellow bar and calibrated track markers give an independent position in metres. |
| Train and quantize the speed model | [Multi-session training](analysis/develop_multisession_r06.py), [quantization study](analysis/phase03_r07_quantization.py), [firmware export](analysis/phase03_r07_export.py) | Trains the floating-point model, compares post-training quantization with quantization-aware training, and exports five model variants for the C3. |
| Score the final sessions | [Assessment driver](tools/review_amended_final_r05.py), [scoring implementation](analysis/final_assessment_amended_r05.py) | Checks which captures qualify, then compares distance estimates with the camera reference. The submission includes both [individual journey scores](../results/journeys.csv) and [group results](../results/group-models.csv). |

## Research environment

The live and full-dataset workflows retain the experiment’s original directory layout. Collecting new runs requires configured boards, a broker, and an operator running OBS. Repeating the full training and assessment requires the original session archives, source videos, and frozen manifests. The filmed replay above includes all its inputs.

Dependencies are grouped by task in the [MQTT and progress requirements](analysis/requirements-mqtt.txt), [serial capture requirements](analysis/requirements.txt), and [video and numerical analysis requirements](analysis/video-requirements.txt). The [software guide](../software.md) lists the board firmware and library versions used for the experiment.
