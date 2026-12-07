# Experiment analysis

Use this index to trace a measurement from the Nano capture to the final distance score. The research scripts use the original session archives. For a replay with bundled inputs, see the [filmed example](../../example/README.md).

## Sensor capture and reconstruction

| Python file | Purpose |
| --- | --- |
| [capture_bench.py](capture_bench.py) | Records a USB bench run and saves raw accelerometer counts alongside their provisional conversion to SI units. |
| [capture_mqtt.py](capture_mqtt.py) | Records the Nano’s FIFO packets over MQTT and saves acquisition diagnostics. |
| [mqtt_protocol.py](mqtt_protocol.py) | Decodes packet contents and reconstructs accelerometer samples and timestamps from the sensor FIFO. |
| [phase02_capture_expectations.py](phase02_capture_expectations.py) | Derives expected complete feature windows and model predictions from a raw Nano capture for comparison with the C3 output. |

## Camera calibration and tracking

| Python file | Purpose |
| --- | --- |
| [align_optical_sync.py](align_optical_sync.py) | Fits the relation between video and sensor time using LED pulses and checks the fit against independent middle pulses. |
| [calibrate_plane.py](calibrate_plane.py) | Fits an image-to-track-plane transformation and checks it against separate calibration targets. |
| [calibrate_plane_cubic.py](calibrate_plane_cubic.py) | Fits and evaluates an additional cubic correction along the track after the plane transformation. |
| [reference_geometry_warp.py](reference_geometry_warp.py) | Fits an image registration from observed markers and checks where the transformation is supported. |
| [reference_geometry_anchor.py](reference_geometry_anchor.py) | Anchors the marker search before refining positions for the camera reference. |
| [yellow_bar_tracking.py](yellow_bar_tracking.py) | Locates the train’s yellow reference feature in each frame and reports tracking status. |

## Model development and quantization

| Python file | Purpose |
| --- | --- |
| [phase02_models.py](phase02_models.py) | Implements feature extraction, scaling, ridge regression, a multilayer perceptron, and speed integration. |
| [phase02_train_r02.py](phase02_train_r02.py) | Prepares training and validation data, fits candidate models, and compares their journey estimates. |
| [phase02_export_core.py](phase02_export_core.py) | Exports the frozen Float32 dense model for C++ replay. |
| [phase02_ptq.py](phase02_ptq.py) | Simulates post-training quantization of trained weights and activations on the host. |
| [phase02_qat.py](phase02_qat.py) | Implements quantization-aware training and its gradient calculation on the host. |
| [diagnose_cross_session.py](diagnose_cross_session.py) | Evaluates a previously trained model on other sessions to diagnose changes in performance. |
| [develop_multisession_r06.py](develop_multisession_r06.py) | Trains and selects model candidates using multiple development sessions. |
| [evaluate_r06_confirmation.py](evaluate_r06_confirmation.py) | Verifies the frozen candidate and reserved data, then computes confirmation metrics. |
| [phase03_r07_data.py](phase03_r07_data.py) | Verifies the selected sessions and prepares features and replay data for the r07 quantization study. |
| [phase03_r07_quantization.py](phase03_r07_quantization.py) | Runs the multi-session comparison of post-training quantization and quantization-aware training. |
| [phase03_r07_export.py](phase03_r07_export.py) | Exports the five selected model variants for replay in a non-actuating C3 sketch. |

## Final test design and capture selection

| Python file | Purpose |
| --- | --- |
| [precision_confirmation.py](precision_confirmation.py) | Defines the earlier physical confirmation procedure, including input checks, reference quality and scoring. |
| [final_test_r16.py](final_test_r16.py) | Defines the planned final runs, verifies capture windows, and records checksums for completed sessions. |
| [amended_final_membership.py](amended_final_membership.py) | Selects and verifies the original and supplementary captures used under the first session amendment. |
| [final_membership_parked_retry.py](final_membership_parked_retry.py) | Associates a replacement parked control with the other selected captures after the supplement’s control was interrupted. |
| [restartable_parked_membership.py](restartable_parked_membership.py) | Tracks successive parked-control attempts and verifies which completed control enters the session. |
| [s02_completion_membership_r02.py](s02_completion_membership_r02.py) | Combines the six accepted session 2 captures with the five specified completion runs. |

## Final reference review and scoring

| Python file | Purpose |
| --- | --- |
| [bind_amended_reference_r03.py](bind_amended_reference_r03.py) | Maps the selected session 1 captures and optical observations onto a common review timeline without reading model outputs. |
| [review_s02_completion_reference_r02.py](review_s02_completion_reference_r02.py) | Reviews the completion video and records its optical synchronization and camera-reference checks. |
| [bind_s02_completion_reference_r02.py](bind_s02_completion_reference_r02.py) | Maps the retained and replacement session 2 observations onto the timeline used for reference review. |
| [amended_assessment_gate_r03.py](amended_assessment_gate_r03.py) | Checks capture seals and reference bindings for the earlier amended assessment. |
| [amended_assessment_gate_r05.py](amended_assessment_gate_r05.py) | Verifies both amended groups and their reference checks before final scoring. |
| [final_assessment_amended_r05.py](final_assessment_amended_r05.py) | Computes the frozen models’ final metrics against the accepted camera references. |
