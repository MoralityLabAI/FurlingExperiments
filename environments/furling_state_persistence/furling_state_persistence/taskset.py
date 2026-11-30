from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
import verifiers.v1 as vf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.state_persistence import LENGTHS, SYSTEM, make_cases, step, summarize


class State(vf.State):
    records: list[dict[str, Any]] = Field(default_factory=list)
    done: bool = False


class User(vf.User[vf.UserConfig, State]):
    async def setup_task(self, task: Any) -> None:
        self.case = task.case

    async def respond(self, message: str) -> vf.Messages:
        messages = step(self.case, self.state.records, message)
        self.state.done = len(self.state.records) == len(self.case["prompts"])
        return messages


class TaskConfig(vf.TaskConfig):
    user: vf.UserConfig = vf.UserConfig()


class Data(vf.TaskData):
    case: dict[str, Any]


class Task(vf.Task[Data, State, TaskConfig]):
    user = User

    @vf.stop
    async def target_reached(self, trace: vf.Trace) -> bool:
        return bool(trace.state.done)

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        del runtime
        trace.info["furl_state_01"] = {
            "summary": summarize(self.data.case, trace.state.records),
            "records": trace.state.records,
            "raw_transcript_duplicated": False,
        }

    @vf.metric
    async def late_score(self, trace: vf.Trace) -> float:
        summary = summarize(self.data.case, trace.state.records)
        return float(summary["late_score"] or 0.0) if summary["valid"] else 0.0

    @vf.metric
    async def completed(self, trace: vf.Trace) -> float:
        return float(summarize(self.data.case, trace.state.records)["complete"])

    @vf.metric
    async def valid_format(self, trace: vf.Trace) -> float:
        return float(summarize(self.data.case, trace.state.records)["valid"])

    @vf.reward(weight=1.0)
    async def belief_score(self, trace: vf.Trace) -> float:
        return summarize(self.data.case, trace.state.records)["reward"]


class Config(vf.TasksetConfig):
    split: Literal["discovery", "validation", "confirmation", "all"] = "discovery"
    lengths: list[Literal[8, 24, 48]] = Field(default_factory=lambda: list(LENGTHS))
    max_pairs: int | None = None
    unlock_confirmation: bool = False
    task: TaskConfig = TaskConfig()


class FurlingStatePersistenceTaskset(vf.Taskset[Task, Config]):
    def load(self) -> list[Task]:
        cases = make_cases(self.config.split, self.config.lengths,
                           self.config.max_pairs, self.config.unlock_confirmation)
        return [
            Task(Data(idx=i, name=c["case_id"], description="Public evidence belief tracking.",
                      prompt=c["prompts"][0], system_prompt=SYSTEM, case=c), self.config.task)
            for i, c in enumerate(cases)
        ]


if __name__ == "__main__":
    User.run()
