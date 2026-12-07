# Experiment control and review tools

For the two final accuracy sessions, start with the batch runner and its single-capture coordinator. The sections below also identify the diagnostic and retake tools used during the experiment.

## Session runners and retakes

| Python file | Purpose |
| --- | --- |
| [collect_final_test_r16.py](collect_final_test_r16.py) | Runs the planned final-test batch, prompting for train placement and coordinating one continuous OBS recording per session. |
| [capture_final_test_r16.py](capture_final_test_r16.py) | Collects raw Nano data and C3 predictions for one final-test run. The batch runner handles motion separately. |
| [run_train_session.py](run_train_session.py) | Coordinates one operator-cued train pass and sends the timed motion and stop commands. |
| [collect_inference_session.py](collect_inference_session.py) | Runs an interactive batch for the combined C3 controller, with progress feedback and capture checks. |
| [capture_inference_control.py](capture_inference_control.py) | Coordinates Nano capture and C3 inference for one run without issuing motor commands. |
| [collect_session1_supplement.py](collect_session1_supplement.py) | Collects the two approved session 1 retakes, one moving pass and one parked control. |
| [collect_parked_retry_r01.py](collect_parked_retry_r01.py) | Prompts the operator and collects a replacement stationary control. |
| [collect_s02_completion_r02.py](collect_s02_completion_r02.py) | Checks the C3 state and collects the five remaining session 2 runs. |

## Device communication and checks

| Python file | Purpose |
| --- | --- |
| [c3_ir_control.py](c3_ir_control.py) | Sends diagnostic commands to the C3 infrared controller for an unloaded motor test. |
| [r07_combined_control.py](r07_combined_control.py) | Checks the combined controller’s firmware identity and uses the authenticated MQTT motor-control interface. |
| [inference_client.py](inference_client.py) | Provides the MQTT client and validates C3 inference status and prediction messages. |
| [r07_mqtt_capture_checks.py](r07_mqtt_capture_checks.py) | Checks MQTT session events and summarizes receive or drop faults during live inference. |
| [nano_control.py](nano_control.py) | Queries Nano status and requests a guarded software reboot between captures. |
| [nano_info_retry.py](nano_info_retry.py) | Retries the read-only Nano status query when its reply times out. |

## Local setup

| Python file | Purpose |
| --- | --- |
| [setup_mqtt.py](setup_mqtt.py) | Creates the local broker credentials used to connect the host and boards. |
| [setup_inference_mqtt.py](setup_inference_mqtt.py) | Adds a separate C3 inference account to an existing local broker setup. |
| [setup_mqtt_ui.py](setup_mqtt_ui.py) | Configures an MQTT Explorer login and a read-only broker account for observing traffic. |
| [setup_mqtt_firmware.py](setup_mqtt_firmware.py) | Generates the Nano firmware’s secrets header from private local settings. |
| [setup_inference_firmware.py](setup_inference_firmware.py) | Generates the C3 firmware’s secrets header from private local settings. |

## Final assessment

| Python file | Purpose |
| --- | --- |
| [review_amended_final_r05.py](review_amended_final_r05.py) | Drives the offline reference review and calls the final scoring code after both groups qualify. |
