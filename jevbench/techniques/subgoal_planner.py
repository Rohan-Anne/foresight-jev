"""EXAMPLE planner technique: a higher-level model writes sub-goals; Jev executes them one at a time.

Mechanics template for Rohit's "foundation model on top, Jev in the loop" direction. Not a tuned method.
* on_episode_start: one metered auxiliary-LLM call produces ordered sub-goals.
* decide: Jev sees the current sub-goal (with the full task for context). When Jev says DONE for a sub-goal
  that is not the last, the planner advances and asks Jev again on the same page.
Config: {"max_subgoals": 6}
"""

import json

from ..technique import Technique

PROMPT = ("Split the browser task into the ordered sub-goals a person completes one after another on the website. "
          "Most tasks need 1-4 sub-goals. Return JSON {\"steps\": [\"...\"]}. Do not invent values not in the task.")


class SubgoalPlanner(Technique):
    name = "subgoal_planner"
    version = "1"
    group = "planner"

    def on_episode_start(self, info):
        self.plan, self.index = [info.goal], 0
        try:
            response = self.ctx.llm([{"role": "system", "content": PROMPT}, {"role": "user", "content": info.goal}],
                                    tag="aux:planner", max_tokens=300)
            steps = json.loads(response["choices"][0]["message"]["content"]).get("steps", [])
            steps = [s.strip() for s in steps if isinstance(s, str) and s.strip()]
            self.plan = steps[: int(self.ctx.config.get("max_subgoals", 6))] or [info.goal]
        except Exception as error:  # noqa: BLE001 - planning failure falls back to the plain goal (and is logged)
            self.ctx.log("plan_failed", error=str(error))
        self.ctx.log("plan", steps=self.plan)

    def decide(self, request, call_jev):
        while True:
            sub = self.plan[self.index]
            goal = sub if len(self.plan) == 1 else f"{request.task_goal}\nCurrent step: {sub}"
            decision = call_jev(request.replace(goal=goal))
            if decision["choice"] == "DONE" and self.index + 1 < len(self.plan):
                self.index += 1
                self.ctx.log("advance", to=self.index)
                continue
            return decision
