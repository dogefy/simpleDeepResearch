import operator
from pydantic import BaseModel, Field
from typing import List, Dict, TypedDict, Annotated


class ResearchSubtask(BaseModel):
    name: str = Field(description="子任务名称")
    question: str = Field(description="该子任务需要回答的关键问题")
    deliverable: str = Field(description="该子任务期望的内容")


class ResearchPlan(BaseModel):
    subtasks: List[ResearchSubtask] = Field(description="完整研究需要覆盖的子任务列表")


class ResearchState(TypedDict):
    topic: str
    subtasks: List[ResearchSubtask]
    human_feedback: str
    completed_subtasks: Annotated[List, operator.add]
    final_report: str


class WorkerState(TypedDict):
    research_topic: str
    subtask: ResearchSubtask
    completed_subtasks: Annotated[List, operator.add]
    data: List
    iteration: int
    tool_iteration: int
    messages: Annotated[List, operator.add]
    advice: str
    tool_data: Annotated[List, operator.add]


class Reflect(BaseModel):
    is_complete: bool = Field(description="该子任务所得到的结果是否已经足够完整")
    advice: str = Field(description="给出进一步研究的建议")


class RefineResult(BaseModel):
    is_related: bool = Field(description="该结果是否有与查询相关的内容，标准可以比较宽松")
    content: str = Field(description="精简润色之后的结果，若is_related为False，则内容为空")
