import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_qwq import ChatQwen
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt, Command, Send
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode


from prompts import *
from states import WorkerState, Reflect
from tools import get_all_tools

load_dotenv()


def create_llm(model='qwen3-next-80b-a3b-instruct') -> ChatQwen:
    return ChatQwen(
        model=model,
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("BASE_URL"),
        temperature=0,
    )


def research_worker(state: WorkerState):
    """研究工作者节点：针对分配的子任务进行研究，并提交结果。"""
    print(f"研究工作者开始处理子任务: {state['subtask'].name}")
    research_worker_llm = create_llm().bind_tools(get_all_tools())

    advice = state.get("advice", None)
    if advice:
        print(f"根据反思建议，继续研究子任务: {state['subtask'].name}")
        prompt = state['messages'] + ChatPromptTemplate.from_messages(
            [
                (
                    "human",
                    "根据建议进行进一步搜索:\n{advice}\n，然后对总结进行修正",
                ),
            ]
        ).format_messages(advice=advice)

    else:
        print(f"首次研究子任务: {state['subtask'].name}")

        prompt = (
            ChatPromptTemplate.from_messages(
                [
                    ("system", WORKER_SYSTEM_PROMPT),
                    (
                        "human",
                        "研究主题是: {topic}\n你需要研究的是:\n子任务名称: {subtask_name}\n子任务问题: {sub_task_question}\n",
                    ),
                ]
            ).format_messages(
                topic=state["research_topic"],
                subtask_name=state["subtask"].name,
                sub_task_question=state["subtask"].question,
            )
            + state['messages']
        )

    response = research_worker_llm.invoke(prompt)

    return Command(
        update={
            'messages': [response],
        },
        goto="research_tools",
    )


def reflect_worker(state: WorkerState):
    """反思工作者节点：针对分配的子任务进行反思，并提交结果。"""
    print(f"反思工作者开始处理子任务: {state['subtask'].name}")

    research_worker_llm = create_llm('qwen3-max-2025-09-23').with_structured_output(
        Reflect
    )

    idx = state.get("iteration")
    if idx < 2:

        prompt = [
            ("system", REFLECT_SYSTEM_PROMPT),
            (
                "human",
                "子任务: {subtask_name}\n研究的关键问题是:\n{subtask_question}\n初步结果是:\n{data}\n请反思结果是否足够完整，如果不完整，请给出进一步研究的建议。",
            ),
        ]
        messages = ChatPromptTemplate.from_messages(prompt).format_messages(
            subtask_name=state["subtask"].name,
            subtask_question=state["subtask"].question,
            data=state['tool_data'],
        )
        reflection = research_worker_llm.invoke(messages)
        print(f"反思结果: {reflection}")
        if not reflection.is_complete:
            # if True:
            return Command(
                update={'advice': reflection.advice},
                goto="research_worker",
            )
        else:
            return Command(
                update={
                    'advice': None,
                    "completed_subtasks": [
                        {"name": state["subtask"].name, "data": state['data']}
                    ],
                },
                goto=END,
            )
    else:
        return Command(
            update={
                'advice': None,
                "completed_subtasks": [
                    {"name": state["subtask"].name, "data": state['tool_data']}
                ],
            },
            goto=END,
        )


def exectute_tool_call(tool, args):
    """执行单个工具调用"""
    print(f"执行工具: {tool.name}，参数: {args}")
    args = dict(args)
    result = tool.invoke(args)
    # print(f"工具结果: {result}")
    return result


def research_tools(state: WorkerState) -> List[Dict]:
    """执行研究所需的工具"""
    print("执行研究工具...")

    recent_messages = state['messages'][-1]
    has_tool_calls = bool(recent_messages.tool_calls)
    tool_iteration = state.get('tool_iteration', 0)
    state['tool_iteration'] = tool_iteration + 1

    if not has_tool_calls or tool_iteration > 2:
        print("没有工具调用，继续研究...")
        return Command(
            update={
                'data': recent_messages.content,
                'iteration': state.get('iteration', 0) + 1,
            },
            goto="reflect_worker",
        )

    tools = get_all_tools()
    tools_by_name = {tool.name: tool for tool in tools}
    tools_calls = recent_messages.tool_calls
    all_results = []
    observations = []
    for tool_call in tools_calls:
        print(tool_call)
        tool_result = exectute_tool_call(
            tools_by_name[tool_call['name']], tool_call['args']
        )
        observation = "\n\n"

        for item in tool_result:
            if "title" in item:
                observation += (
                    "title: " + item["title"] + "\ncontent: " + item["content"] + "\n\n"
                )
            else:
                observation += '数据库中未能找到相关信息。'
                tool_result.remove(item)
        all_results.append(tool_result)
        observations.append(observation)

    tool_outputs = [
        ToolMessage(
            content=observation, name=tool_call["name"], tool_call_id=tool_call["id"]
        )
        for observation, tool_call in zip(observations, tools_calls)
    ]
    return Command(
        goto="research_worker",
        update={
            'messages': tool_outputs,
            'tool_data': all_results,
        },
    )


def build_research_worker_subgraph():

    graph = StateGraph(WorkerState)

    graph.add_node("research_worker", research_worker)
    graph.add_node("reflect_worker", reflect_worker)
    graph.add_node("research_tools", research_tools)

    graph.add_edge(START, "research_worker")

    checkpointer = InMemorySaver()
    return graph.compile(
        checkpointer=checkpointer,
    )


if __name__ == "__main__":

    build_research_worker_subgraph()
