"""Strict raw FIFO reconstruction. No evenly spaced samples are invented."""

import hashlib
import math
import re
import statistics
import struct

from capture_bench import FIELDS, SCALE, key_values

PROFILE = "DSO_DSOX_4g_fifo_candidate"
MAX_FIFO_WORDS_PER_PACKET = 96
MQTT_FIELDS = FIELDS + [
    "fifo_slot",
    "timestamp_raw_ticks",
    "t_mcu_read_begin_us",
    "t_mcu_read_end_us",
    "packet_sequence",
]

SYNC_CLOCK_FIELDS = [
    "t_mcu_sensor_before_begin_us",
    "t_mcu_sensor_before_end_us",
    "t_mcu_gpio_begin_us",
    "t_mcu_gpio_end_us",
    "t_mcu_sensor_after_begin_us",
    "t_mcu_sensor_after_end_us",
]
SYNC_FIELDS = [
    "session_id",
    "run_id",
    "boot_id",
    "event_sequence",
    "level",
    "sensor_before_raw_hex",
    "sensor_after_raw_hex",
    "sensor_before_ticks",
    "sensor_after_ticks",
    "sensor_before_unwrapped_ticks",
    "sensor_after_unwrapped_ticks",
    "sensor_bracket_us_candidate",
] + SYNC_CLOCK_FIELDS
SYNC_CONFIG = {
    "sync_protocol": "optical_edges_v0.1",
    "sync_pin": "LED_BUILTIN_D13",
    "sync_pattern": "triple_500ms_10s_mcu",
    "sync_counter_register": "0x40",
    "sync_counter_bytes": "4",
    "sync_buffer_slots": "16",
    "sync_max_bracket_ticks": "4096",
}


def unsigned(value):
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError("Expected nonnegative decimal integer")
    return int(value)


class FifoDecoder:
    def __init__(self, tick_numerator_us=25, tick_denominator=1):
        if tick_numerator_us <= 0 or tick_denominator <= 0:
            raise ValueError("Timestamp scale must be positive")
        self.tick_numerator_us = tick_numerator_us
        self.tick_denominator = tick_denominator
        self.slot = None
        self.values = {}
        self.emitted = False
        self.last_tick = None
        self.unwrapped = 0
        self.rows = self.words = self.accel_words = 0
        self.intervals = []

    def ticks_to_us(self, ticks):
        # Preserve the exact legacy integer representation for v0.1 replay.
        if self.tick_denominator == 1:
            return ticks * self.tick_numerator_us
        return ticks * self.tick_numerator_us / self.tick_denominator

    def accept(self, raw):
        if len(raw) != 7 or bin(raw[0]).count("1") % 2:
            raise ValueError("Invalid FIFO word length or tag parity")
        sensor, slot = raw[0] >> 3, (raw[0] >> 1) & 3
        if sensor not in (2, 4):
            raise ValueError("Unexpected FIFO sensor/compression tag")
        if sensor == 4 and raw[5:] != b"\x00\x04":
            raise ValueError("Timestamp FIFO metadata indicates unexpected batch rates")
        if slot != self.slot:
            if self.slot is not None and (
                not self.emitted or slot != (self.slot + 1) % 4
            ):
                raise ValueError("Missing FIFO timestamp/sample or skipped time slot")
            self.slot, self.values, self.emitted = slot, {}, False
        if sensor in self.values:
            raise ValueError("Repeated sensor in a FIFO time slot")
        self.values[sensor] = raw[1:]
        self.words += 1
        self.accel_words += sensor == 2
        if len(self.values) != 2:
            return None
        tick = int.from_bytes(self.values[4][:4], "little")
        if self.last_tick is None:
            self.unwrapped = tick
        else:
            delta = (tick - self.last_tick) & 0xFFFFFFFF
            # Each slot must have a real timestamp near the nominal 104 Hz
            # period. Reject resets/missing slots, including modulo-4 aliases.
            if not 250 <= delta <= 550:
                raise ValueError(
                    "Invalid sensor timestamp interval: gap, reset, or wrong profile"
                )
            self.unwrapped += delta
            self.intervals.append(self.ticks_to_us(delta))
        self.last_tick = tick
        self.emitted = True
        self.rows += 1
        return (
            self.ticks_to_us(self.unwrapped),
            struct.unpack("<hhh", self.values[2]),
            slot,
            tick,
        )

    def finish(self):
        if self.slot is not None and not self.emitted:
            raise ValueError("Unpaired final FIFO timestamp/sample")


class Protocol:
    def __init__(self, session, run, token, duration_ms):
        self.ids = [session, run, token]
        self.duration_ms = duration_ms
        self.ready = self.started = self.ended = False
        self.config = self.terminal = None
        self.fifo = FifoDecoder()
        self.digests = {}
        self.packet_count = self.duplicates = self.foreign = 0
        self.last_read_end = 0
        self.norms = []
        self.clipped = 0
        self.ready_version = None
        self.timestamp_conversion = "nominal_25us_v1"
        self.sync_events = []
        self.sync_last_tick = None
        self.sync_unwrapped = 0
        self.sync_last_mcu_end = 0

    def accept(self, topic, payload, retained=False):
        if retained:
            raise ValueError(
                "Retained capture message rejected; clear stale retained topic before retry"
            )
        line = payload.decode("ascii")
        parts = line.split(",")
        kind = parts[0]
        if kind == "INFO":
            # Read-only lifecycle discovery may occur while another recorder
            # owns acquisition. It is not a sample or a capture identity.
            valid_hex = lambda value: len(value) == 32 and all(
                c in "0123456789abcdef" for c in value
            )
            if (
                not topic.endswith("/status")
                or len(parts) != 5
                or not valid_hex(parts[1])
                or parts[2] not in ("mqtt_recorder_v0.1.11", "mqtt_recorder_v0.1.12")
                or parts[3] not in ("idle", "capture", "drain", "finished")
                or (parts[4] != "NA" and not valid_hex(parts[4]))
            ):
                raise ValueError("Invalid lifecycle INFO")
            return "control", []
        if kind == "RESET_REJECTED":
            if not topic.endswith("/status") or parts != [
                "RESET_REJECTED",
                "busy_or_wrong_token",
            ]:
                raise ValueError("Invalid reset rejection")
            return "control", []
        if kind in ("BOOT", "BUSY"):
            if self.started or kind == "BUSY":
                raise ValueError(
                    "Device reset/reconnected or busy; use a fresh capture after reset"
                )
            return "boot", []
        if len(parts) < 2 or parts[1] != self.ids[2]:
            self.foreign += 1
            if self.started:
                raise ValueError("Foreign capture identity during active recording")
            return "foreign", []
        if kind not in ("READY", "CONFIG", "BEGIN", "F", "SYNC", "END"):
            raise ValueError("Unknown MQTT frame type")
        if (topic.endswith("/data")) != (kind == "F"):
            raise ValueError("Frame published on wrong topic")
        key = (
            kind,
            unsigned(parts[2]) if kind in ("F", "SYNC") and len(parts) > 2 else None,
        )
        digest = hashlib.sha256(payload).digest()
        if key in self.digests:
            if self.digests[key] != digest:
                raise ValueError("Conflicting duplicate MQTT frame")
            self.duplicates += 1
            return "duplicate", []
        if self.ended:
            raise ValueError("New message after END")
        self.digests[key] = digest
        if kind == "READY":
            if (
                self.started
                or len(parts) != 3
                or parts[2]
                not in (
                    "mqtt_recorder_v0.1",
                    "mqtt_recorder_v0.2",
                    "mqtt_recorder_v0.3",
                )
            ):
                raise ValueError("Invalid READY")
            self.ready_version = parts[2]
            self.ready = True
        elif kind == "CONFIG":
            if not self.ready or self.started or self.config is not None:
                raise ValueError("Unexpected CONFIG")
            self.config = key_values(",".join(parts[2:]))
            expected = {
                "configuration_ok": "1",
                "profile": PROFILE,
                "who": "0x6C",
                "address": "0x6A",
                "odr_nominal_hz": "104",
                "ctrl1_xl": "0x48",
                "ctrl3_c": "0x44",
                "ctrl8_xl": "0x00",
                "ctrl10_c": "0x20",
                "fifo_ctrl2": "0x00",
                "fifo_ctrl3": "0x04",
                "fifo_ctrl4": "0x46",
                "warmup_samples": "20",
                "raw_units": "counts",
            }
            if any(self.config.get(k) != v for k, v in expected.items()):
                raise ValueError("Sensor configuration/profile not verified")
            if self.config.get("firmware_revision") in (
                "mqtt_recorder_v0.1.8",
                "mqtt_recorder_v0.1.9",
                "mqtt_recorder_v0.1.10",
                "mqtt_recorder_v0.1.11",
                "mqtt_recorder_v0.1.12",
            ):
                buffering = {
                    "acquisition_service": "network_progress",
                    "buffer_slots": "8",
                    "buffer_slot_words": "96",
                    "acquisition_poll_ms": "5",
                }
                if any(self.config.get(k) != v for k, v in buffering.items()):
                    raise ValueError("Acquisition buffer configuration not verified")
            if self.config.get("firmware_revision") in (
                "mqtt_recorder_v0.1.9",
                "mqtt_recorder_v0.1.10",
                "mqtt_recorder_v0.1.11",
                "mqtt_recorder_v0.1.12",
            ):
                if (
                    self.config.get("publish_write") != "coalesced_driver_call"
                    or self.config.get("publish_packet_capacity") != "1728"
                ):
                    raise ValueError("Publication write configuration not verified")
            version = self.config.get("protocol")
            if version == "mqtt_fifo_v0.3":
                if self.config.get("firmware_revision") not in (
                    "mqtt_recorder_v0.1.10",
                    "mqtt_recorder_v0.1.11",
                    "mqtt_recorder_v0.1.12",
                ) or any(self.config.get(k) != v for k, v in SYNC_CONFIG.items()):
                    raise ValueError("Optical event configuration not verified")
            elif self.config.get("firmware_revision") in (
                "mqtt_recorder_v0.1.10",
                "mqtt_recorder_v0.1.11",
                "mqtt_recorder_v0.1.12",
            ):
                raise ValueError("Optical recorder requires protocol v0.3")
            if version == "mqtt_fifo_v0.1":
                if (
                    self.ready_version != "mqtt_recorder_v0.1"
                    or self.config.get("timestamp_tick_us") != "25"
                ):
                    raise ValueError("Legacy timestamp convention not verified")
            elif version in ("mqtt_fifo_v0.2", "mqtt_fifo_v0.3"):
                expected_clock = {
                    "ctrl2_g": "0x40",
                    "ctrl7_g": "0x00",
                    "freq_fine_read_ok": "1",
                    "clock_mode": "gyro_enabled_factory_trim",
                    "timestamp_tick_nominal_us": "25",
                    "timestamp_tick_numerator_us": "50000",
                }
                expected_ready = (
                    "mqtt_recorder_v0.3"
                    if version == "mqtt_fifo_v0.3"
                    else "mqtt_recorder_v0.2"
                )
                if self.ready_version != expected_ready or any(
                    self.config.get(k) != v for k, v in expected_clock.items()
                ):
                    raise ValueError("Gyro-enabled clock configuration not verified")
                raw = unsigned(self.config.get("freq_fine_raw", ""))
                signed = self.config.get("freq_fine_signed", "")
                if raw > 255 or signed != str(raw if raw < 128 else raw - 256):
                    raise ValueError("Factory trim encoding not verified")
                denominator = unsigned(
                    self.config.get("timestamp_tick_denominator", "")
                )
                if denominator != 2000 + 3 * int(signed):
                    raise ValueError("Factory timestamp scale not verified")
                self.fifo = FifoDecoder(50000, denominator)
                self.timestamp_conversion = "gyro_factory_freq_fine_v2"
            else:
                raise ValueError("Unknown timestamp protocol version")
        elif kind == "BEGIN":
            if (
                self.config is None
                or self.started
                or parts[2:] != [f"duration_ms={self.duration_ms}"]
            ):
                raise ValueError("Invalid BEGIN/duration")
            self.started = True
        elif kind == "F":
            if (
                not self.started
                or len(parts) != 7
                or unsigned(parts[2]) != self.packet_count
            ):
                raise ValueError(
                    "Data before BEGIN, malformed packet, or missing packet sequence"
                )
            begin, end = unsigned(parts[3]), unsigned(parts[4])
            if begin < self.last_read_end or end < begin:
                raise ValueError("MCU read clock regressed")
            status = bytes.fromhex(parts[5])
            raw = bytes.fromhex(parts[6])
            if (
                len(status) != 2
                or status[1] & 0x68
                or not 7 <= len(raw) <= MAX_FIFO_WORDS_PER_PACKET * 7
                or len(raw) % 7
                or (status[0] | ((status[1] & 3) << 8)) < len(raw) // 7
            ):
                raise ValueError(
                    "FIFO status, overrun/full flag, or raw packet length invalid"
                )
            self.packet_count += 1
            self.last_read_end = end
            rows = []
            for offset in range(0, len(raw), 7):
                sample = self.fifo.accept(raw[offset : offset + 7])
                if sample is None:
                    continue
                timestamp, xyz, slot, tick = sample
                scaled = [v * SCALE for v in xyz]
                self.norms.append(math.hypot(*scaled))
                self.clipped += any(abs(v) >= 32760 for v in xyz)
                rows.append(
                    self.ids
                    + [self.fifo.rows - 1, timestamp]
                    + scaled
                    + [1, 0]
                    + list(xyz)
                    + [slot, tick, begin, end, self.packet_count - 1]
                )
            return "data", rows
        elif kind == "SYNC":
            if (
                not self.started
                or self.config.get("protocol") != "mqtt_fifo_v0.3"
                or len(parts) != 12
            ):
                raise ValueError("Unexpected or malformed optical event")
            sequence, level = unsigned(parts[2]), unsigned(parts[3])
            if sequence != len(self.sync_events) or level != (
                1 if sequence % 2 == 0 else 0
            ):
                raise ValueError("Optical event sequence/level missing or invalid")
            if any(not re.fullmatch(r"[0-9a-f]{8}", value) for value in parts[4:6]):
                raise ValueError(
                    "Optical counter bytes must be four lowercase hex bytes"
                )
            before, after = [
                int.from_bytes(bytes.fromhex(value), "little") for value in parts[4:6]
            ]
            clocks = [unsigned(value) for value in parts[6:]]
            if (
                any(value > 0xFFFFFFFFFFFFFFFF for value in clocks)
                or any(b < a for a, b in zip(clocks, clocks[1:]))
                or clocks[0] < self.sync_last_mcu_end
            ):
                raise ValueError("Optical MCU read/write windows regress")
            delta = (after - before) & 0xFFFFFFFF
            if not 0 < delta <= 4096:
                raise ValueError("Optical sensor counter bracket invalid")
            if self.sync_last_tick is None:
                unwrapped_before = before
            else:
                gap = (before - self.sync_last_tick) & 0xFFFFFFFF
                if not 0 < gap < 0x80000000:
                    raise ValueError("Optical sensor counter regressed or stalled")
                unwrapped_before = self.sync_unwrapped + gap
            unwrapped_after = unwrapped_before + delta
            values = (
                self.ids
                + [
                    sequence,
                    level,
                    parts[4],
                    parts[5],
                    before,
                    after,
                    unwrapped_before,
                    unwrapped_after,
                    self.fifo.ticks_to_us(delta),
                ]
                + clocks
            )
            self.sync_events.append(dict(zip(SYNC_FIELDS, values)))
            self.sync_last_tick, self.sync_unwrapped = after, unwrapped_after
            self.sync_last_mcu_end = clocks[-1]
            return "sync", []
        elif kind == "END":
            if not self.started:
                raise ValueError("END before BEGIN")
            self.fifo.finish()
            self.terminal = key_values(",".join(parts[2:]))
            for name in (
                "packets",
                "fifo_words",
                "accel_words",
                "read_failures",
                "fifo_faults",
                "max_service_gap_us",
                "ok",
            ):
                self.terminal[name] = unsigned(self.terminal[name])
            if (
                self.terminal["packets"] != self.packet_count
                or self.terminal["fifo_words"] != self.fifo.words
                or self.terminal["accel_words"] != self.fifo.rows
            ):
                raise ValueError("Final packet/FIFO/sample counts do not reconcile")
            buffer_fields = (
                "buffer_faults",
                "acquired_fifo_words",
                "buffered_words",
                "peak_buffered_words",
            )
            if self.config.get("firmware_revision") in (
                "mqtt_recorder_v0.1.8",
                "mqtt_recorder_v0.1.9",
                "mqtt_recorder_v0.1.10",
                "mqtt_recorder_v0.1.11",
                "mqtt_recorder_v0.1.12",
            ) or any(name in self.terminal for name in buffer_fields):
                for name in buffer_fields:
                    self.terminal[name] = unsigned(self.terminal.get(name, ""))
                if (
                    self.terminal["acquired_fifo_words"] < self.terminal["fifo_words"]
                    or self.terminal["peak_buffered_words"]
                    > 8 * MAX_FIFO_WORDS_PER_PACKET
                    or self.terminal["buffered_words"]
                    > self.terminal["peak_buffered_words"]
                    or self.terminal["buffered_words"]
                    > self.terminal["acquired_fifo_words"] - self.terminal["fifo_words"]
                ):
                    raise ValueError("Acquisition buffer counts do not reconcile")
                if self.terminal["ok"] == 1 and (
                    self.terminal["buffer_faults"]
                    or self.terminal["buffered_words"]
                    or self.terminal["acquired_fifo_words"]
                    != self.terminal["fifo_words"]
                ):
                    raise ValueError(
                        "Successful END has acquisition buffer loss or undelivered words"
                    )
            if self.config.get("protocol") == "mqtt_fifo_v0.3":
                for name in (
                    "sync_events",
                    "sync_acquired",
                    "sync_buffered",
                    "sync_faults",
                    "sync_final_level",
                ):
                    self.terminal[name] = unsigned(self.terminal.get(name, ""))
                terminal = self.terminal
                if (
                    terminal["sync_events"] != len(self.sync_events)
                    or terminal["sync_acquired"]
                    != terminal["sync_events"] + terminal["sync_buffered"]
                    or terminal["sync_buffered"] > 16
                    or terminal["sync_final_level"] != 0
                ):
                    raise ValueError("Optical terminal counts/level do not reconcile")
                if terminal["ok"] == 1 and (
                    terminal["sync_faults"]
                    or terminal["sync_buffered"]
                    or (self.sync_events and self.sync_events[-1]["level"] != 0)
                ):
                    raise ValueError(
                        "Successful END has optical event loss/fault or unmatched high edge"
                    )
            self.ended = True
        return kind.lower(), []

    def summary(self, condition):
        issues = []
        if not self.ended:
            issues.append("Missing verified END; incomplete capture")
        if not self.fifo.rows:
            issues.append("No samples recorded")
        if self.terminal and (
            self.terminal["ok"] != 1
            or self.terminal["reason"] != "duration"
            or self.terminal["read_failures"]
            or self.terminal["fifo_faults"]
            or self.terminal.get("buffer_faults", 0)
            or self.terminal.get("sync_faults", 0)
        ):
            issues.append("Device reports failed/interrupted acquisition")
        span = sum(self.fifo.intervals) / 1e6
        if span < self.duration_ms / 1000 * 0.9:
            issues.append("Recorded device span below 90% of requested duration")
        norm = statistics.mean(self.norms) if self.norms else None
        if (
            condition == "stationary"
            and norm is not None
            and not 0.8 * 9.80665 <= norm <= 1.2 * 9.80665
        ):
            issues.append("Stationary norm outside provisional +/-20% gravity screen")
        if self.clipped:
            issues.append("Near-full-scale raw samples")
        return {
            "issues": issues,
            "rows": self.fifo.rows,
            "packets": self.packet_count,
            "optical_sync_events": len(self.sync_events),
            "optical_sync_max_sensor_bracket_us_candidate": max(
                (event["sensor_bracket_us_candidate"] for event in self.sync_events),
                default=None,
            ),
            "optical_synchronization_accepted": False,
            "duplicate_messages": self.duplicates,
            "foreign_messages_before_begin": self.foreign,
            "near_full_scale_rows": self.clipped,
            "recorded_sensor_span_s": span,
            "sample_interval_median_us": (
                statistics.median(self.fifo.intervals) if self.fifo.intervals else None
            ),
            "sample_interval_max_us": (
                max(self.fifo.intervals) if self.fifo.intervals else None
            ),
            "effective_sample_hz": (
                1e6 / statistics.mean(self.fifo.intervals)
                if self.fifo.intervals
                else None
            ),
            "mean_acceleration_norm_m_s2_candidate_scale": norm,
            "device_configuration": self.config,
            "device_status": self.terminal,
            "exact_sensor_identity_confirmed": False,
            "timestamp_conversion": self.timestamp_conversion,
            "timestamp_tick_numerator_us": self.fifo.tick_numerator_us,
            "timestamp_tick_denominator": self.fifo.tick_denominator,
            "timestamp_source": (
                "FIFO sensor counter, nominal 25 us/tick"
                if self.timestamp_conversion == "nominal_25us_v1"
                else "FIFO sensor counter, candidate factory-trim conversion with gyro enabled"
            ),
            "timestamp_association": "same TAG_CNT slot; no interpolation; candidate DSO/DSOX mapping",
        }
