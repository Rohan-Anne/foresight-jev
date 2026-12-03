"""Plain Jev: every decision is a Jev call with the unmodified request. The reference for every comparison."""

from ..technique import Technique


class Baseline(Technique):
    name = "baseline"
    version = "1"
    group = "baseline"
