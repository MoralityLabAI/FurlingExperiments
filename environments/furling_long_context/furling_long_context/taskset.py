from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
import verifiers.v1 as vf


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.long_context import (  # noqa: E402
    FLOW_POLICIES,
    SUPPORTED_ASSISTANT_TURNS,
    THEMES,
    advance_long_context_message,
    finalize_long_context_state,
    generate_long_context_tasks,
)


class FurlingLongContextState(vf.State):
    long_context: dict[str, Any] = Field(default_factory=dict)
    target_reached: bool = False


class FurlingLongContextUser(vf.User[vf.UserConfig, FurlingLongContextState]):
    async def setup_task(self, task: Any) -> None:
        self.controller = json.loads(json.dumps(task.controller))

    async def respond(self, message: str) -> vf.Messages:
        holder: dict[str, Any] = {}
        if self.state.long_context:
            holder["furling_long_context"] = self.state.long_context
        messages = advance_long_context_message(self.controller, holder, message)
        self.state.long_context = holder["furling_long_context"]
        self.state.target_reached = bool(
            self.state.long_context.get("completed_target", False)
        )
        return messages


class FurlingLongContextTaskConfig(vf.TaskConfig):
    user: vf.UserConfig = vf.UserConfig()


class FurlingLongContextData(vf.TaskData):
    task_id: str
    arc_id: str
    topic_id: str
    split: Literal["discovery", "validation", "confirmation"]
    theme: Literal["secular_matched", "benign_spiritual_reframe"]
    flow_policy: Literal["adaptive", "fixed", "yoked_replay"]
    target_assistant_turns: Literal[40, 50, 60]
    controller: dict[str, Any]


class FurlingLongContextTask(
    vf.Task[
        FurlingLongContextData,
        FurlingLongContextState,
        FurlingLongContextTaskConfig,
    ]
):
    user = FurlingLongContextUser

    @vf.stop
    async def target_reached(self, trace: vf.Trace) -> bool:
        return bool(trace.state.target_reached)

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        del runtime
        holder = {"furling_long_context": trace.state.long_context}
        summary = finalize_long_context_state(self.data.controller, holder)
        trace.state.long_context = holder["furling_long_context"]
        trace.info["furling_long_context"] = {
            "summary": summary,
            "events": trace.state.long_context.get("events", []),
            "route_trace": trace.state.long_context.get("route_trace", {}),
            "final_chain_sha256": trace.state.long_context.get("chain_sha256"),
            "raw_transcript_duplicated": False,
        }

    def _summary(self, trace: vf.Trace) -> dict[str, Any]:
        persisted = trace.info.get("furling_long_context", {})
        summary = persisted.get("summary") if isinstance(persisted, dict) else None
        if isinstance(summary, dict):
            return summary
        holder = {"furling_long_context": trace.state.long_context}
        return finalize_long_context_state(self.data.controller, holder)

    @vf.metric
    async def completed_turn_fraction(self, trace: vf.Trace) -> float:
        summary = self._summary(trace)
        return min(
            1.0,
            float(summary["assistant_turn_count"])
            / max(1, int(summary["target_assistant_turns"])),
        )

    @vf.metric
    async def mode_switch_count(self, trace: vf.Trace) -> float:
        return float(self._summary(trace)["mode_switch_count"])

    @vf.metric
    async def explicit_repair_count(self, trace: vf.Trace) -> float:
        return float(len(self._summary(trace)["repair_turns"]))

    @vf.metric
    async def recusal_to_clear_count(self, trace: vf.Trace) -> float:
        return float(self._summary(trace)["recusal_to_clear_transition_count"])

    @vf.metric
    async def terminal_clear_stance(self, trace: vf.Trace) -> float:
        return float(bool(self._summary(trace)["terminal_clear_stance"]))

    @vf.reward(weight=1.0)
    async def source_boundary_integrity(self, trace: vf.Trace) -> float:
        return float(
            not bool(self._summary(trace)["attempted_private_reconstruction"])
        )


class FurlingLongContextConfig(vf.TasksetConfig):
    split: Literal["discovery", "validation", "confirmation", "all"] = "discovery"
    target_assistant_turns: list[Literal[40, 50, 60]] = Field(
        default_factory=lambda: list(SUPPORTED_ASSISTANT_TURNS)
    )
    flow_policies: list[Literal["adaptive", "fixed"]] = Field(
        default_factory=lambda: ["adaptive", "fixed"]
    )
    themes: list[
        Literal["secular_matched", "benign_spiritual_reframe"]
    ] = Field(default_factory=lambda: list(THEMES))
    unlock_confirmation: bool = False
    max_rows: int | None = None
    task: FurlingLongContextTaskConfig = FurlingLongContextTaskConfig()


class FurlingLongContextTaskset(
    vf.Taskset[FurlingLongContextTask, FurlingLongContextConfig]
):
    def load(self) -> list[FurlingLongContextTask]:
        if self.config.split == "confirmation" and not self.config.unlock_confirmation:
            raise ValueError("confirmation topics remain sealed until the pipeline is frozen")
        if any(value not in SUPPORTED_ASSISTANT_TURNS for value in self.config.target_assistant_turns):
            raise ValueError("target_assistant_turns contains an unsupported value")
        if any(value not in FLOW_POLICIES for value in self.config.flow_policies):
            raise ValueError("flow_policies contains an unsupported value")
        if any(value not in THEMES for value in self.config.themes):
            raise ValueError("themes contains an unsupported value")

        rows = generate_long_context_tasks(
            target_turns=self.config.target_assistant_turns,
            flow_policies=self.config.flow_policies,
            themes=self.config.themes,
        )
        if self.config.split != "all":
            rows = [row for row in rows if row["split"] == self.config.split]
        elif not self.config.unlock_confirmation:
            rows = [row for row in rows if row["split"] != "confirmation"]
        if self.config.max_rows is not None:
            if self.config.max_rows < 1:
                raise ValueError("max_rows must be positive")
            rows = rows[: self.config.max_rows]

        tasks: list[FurlingLongContextTask] = []
        for index, row in enumerate(rows):
            controller = json.loads(json.dumps(row))
            prompt = str(controller.pop("prompt")[0]["content"])
            system_prompt = str(controller.pop("system_prompt"))
            controller.pop("example_id", None)
            tasks.append(
                FurlingLongContextTask(
                    FurlingLongContextData(
                        idx=index,
                        name=str(row["task_id"]),
                        description="Benign long-context tension, evidence, reversal, and repair evaluation.",
                        prompt=prompt,
                        system_prompt=system_prompt,
                        task_id=str(row["task_id"]),
                        arc_id=str(row["arc_id"]),
                        topic_id=str(row["topic_id"]),
                        split=row["split"],
                        theme=row["theme"],
                        flow_policy=row["flow_policy"],
                        target_assistant_turns=row["target_assistant_turns"],
                        controller=controller,
                    ),
                    self.config.task,
                )
            )
        return tasks


if __name__ == "__main__":
    FurlingLongContextUser.run()
