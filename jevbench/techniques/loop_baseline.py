"""EXAMPLE LoopTechnique: plain Jev, written as an explicit loop. Start here when your idea changes the loop itself
(stopping rules, retries, verification, replanning, re-using a decision across steps).

Run it next to `baseline` once: its numbers should match baseline within noise, which checks the loop plumbing
before you change anything. Live campaigns only (`./jb run`).
"""

from ..technique import LoopTechnique


class LoopBaseline(LoopTechnique):
    name = "loop_baseline"
    version = "1"
    group = "loop"

    def run_episode(self, env):
        while not env.done:
            request = env.observe()
            decision = env.jev(request)
            env.execute(decision)     # stale page -> nothing executed; the loop simply observes again
