"""Retry only read-only INFO on a missing reply; reset/motion commands are never retried."""

import re

from nano_control import NanoLink as OriginalLink


class NanoLink(OriginalLink):
    def wait(self, prefix, *, after=0, timeout=5):
        match = re.fullmatch(r"INFO,([0-9a-f]{32}),", prefix)
        attempts = 3 if match else 1
        for attempt in range(attempts):
            try:
                return super().wait(prefix, after=after, timeout=timeout)
            except RuntimeError as error:
                if attempt + 1 == attempts or not str(error).startswith(
                    "No matching Nano reply before timeout"
                ):
                    raise
                after = self.send("INFO " + match.group(1))
        raise AssertionError("Unreachable INFO retry state")
