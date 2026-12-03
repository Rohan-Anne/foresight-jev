"""Plain Jev again, under a second name. Include it in a comparison to measure Jev's own run-to-run noise:
its "agreement with baseline" is the ceiling any technique can reach, and its success difference shows how much
two identical systems differ by chance."""

from ..technique import Technique


class JevRepeat(Technique):
    name = "jev_repeat"
    version = "1"
    group = "baseline"
