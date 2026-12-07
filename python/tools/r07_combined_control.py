"""Exact r12 firmware filter, retaining the existing authenticated motor transport."""

from c3_ir_control import TRAIN_FIRMWARE
from c3_ir_control import Link as OriginalLink

FIRMWARE = "c3_train_inference_v0.1.2"


class Link(OriginalLink):
    def __init__(self, firmware=FIRMWARE):
        if firmware != FIRMWARE:
            raise ValueError("Only the frozen r12 combined candidate is supported")
        super().__init__(TRAIN_FIRMWARE)
        self.firmware = FIRMWARE
