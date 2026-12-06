"""Group B technique: send Jev only the candidate elements a cheap ranker scores in its top k.

On Mind2Web every candidate carries `rank`, its position in the official MindAct ranker (DeBERTa-v3-base
cross-encoder) that already chose the 50 candidates; this keeps the top `k` elements (all actions of an element stay
or go together) plus scroll/wait controls. On 7,288 train steps the human's element survives top-25 98.3% of the
time while 45% of actions are dropped. Pages without ranks (live sites, until a ranker runs there) are sent unchanged.
Config: {"k": 25}
"""

from ..technique import Technique


class PruneRank(Technique):
    name = "prune_rank"
    version = "1"
    group = "B"

    def decide(self, request, call_jev):
        k = int(self.ctx.config.get("k", 25))
        actions = request.page["actions"]
        if not any("rank" in a for a in actions):
            self.ctx.log("rank_missing")
            return call_jev(request)
        smaller = request.replace()
        smaller.page["actions"] = [a for a in actions if "rank" not in a or a["rank"] < k]
        self.ctx.log("pruned", before=len(actions), after=len(smaller.page["actions"]))
        return call_jev(smaller)
