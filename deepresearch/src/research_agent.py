import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_qwq import ChatQwen
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt, Command, Send
from langgraph.checkpoint.memory import InMemorySaver

from states import ResearchState, ResearchSubtask, ResearchPlan
from prompts import *
from worker import build_research_worker_subgraph, research_worker

load_dotenv()


def create_llm() -> ChatQwen:
    return ChatQwen(
        model="qwen3-next-80b-a3b-instruct",
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("BASE_URL"),
        temperature=0,
    )


def planner_node(state: ResearchState):
    """规划节点：将研究主题拆分为子任务列表，并且和用户进行交互，直到满意为止。"""
    planner = create_llm().with_structured_output(ResearchPlan)
    print("进入规划节点...")

    if state.get('human_feedback') != None:
        feedback = state['human_feedback']
        plan = state['subtasks']
        print("处理用户反馈，重新规划子任务列表...用户反馈:", feedback)

        prompt = [
            ("system", PLANNER_SYSTEM_PROMPT),
            (
                "human",
                "请根据以下用户建议修改子任务列表:\n{suggestions}\n当前子任务列表:\n{subtasks}",
            ),
        ]
        messages = ChatPromptTemplate.from_messages(prompt).format_messages(
            suggestions=feedback,
            subtasks="\n".join(
                [
                    f"- {subtask.name}: {subtask.question} (期望交付: {subtask.deliverable})"
                    for subtask in plan
                ]
            ),
        )
        plan = planner.invoke(messages)

    else:
        print("进入规划节点，当前研究主题:", state["topic"])
        prompt = [
            ("system", PLANNER_SYSTEM_PROMPT),
            ("human", "研究主题: {topic}"),
        ]
        messages = ChatPromptTemplate.from_messages(prompt).format_messages(
            topic=state["topic"]
        )
        plan = planner.invoke(messages)

    return Command(
        update={"subtasks": plan.subtasks},
        goto="plan_human_feedback",
    )


def plan_human_feedback(state: ResearchState):
    """处理规划节点中的人类反馈"""
    feedback = interrupt(
        {
            "instructions": "请审核上述子任务列表，回复是否批准（输入ok表示批准），如果不批准，请提供修改建议。",
            "plan": state["subtasks"],
        }
    )
    print("收到用户反馈:", feedback)
    if feedback['approve'] is True:
        return Command(update={"human_feedback": None}, goto='plan_feedback_router')
    else:
        suggestions = feedback.get('suggestions', '')
        return Command(update={"human_feedback": suggestions}, goto='planner')


def plan_feedback_router(state: ResearchState):
    """似乎assign_workers节点必须是条件边缘的目标节点，
    故不能使用Command命令进行跳转，因此添加此路由节点"""
    return {}


def synthesizer(state: ResearchState) -> Dict[str, object]:
    completed = state["completed_subtasks"]
    topic = state["topic"]

    print(f"所有子任务已完成，正在生成最终研究报告...")

    # 整合所有子任务的报告内容
    context = []
    for i in completed:
        subtask_name = i.get('name', '未知子任务')
        # 假设 i['data'] 包含了子任务的研究结果
        subtask_result = i.get('data', '无结果')
        # print(f"子任务: {subtask_name}，结果: {subtask_result}")
        context.append(f"## 子任务: {subtask_name}\n{subtask_result}")

    context_str = "\n\n".join(context)
    with open(
        "./deepresearch/src/synthesizer_context.md",
        "w",
        encoding="utf-8",
    ) as f:
        f.write(context_str)

    llm = create_llm()

    prompt = ChatPromptTemplate.from_template(
        """你是一个专业的研究员。请根据以下针对不同子任务的研究结果，撰写一份关于"{topic}"的完整研究报告。
        
        报告要求：
        1. 结构清晰，包含摘要、引言、正文（按逻辑组织）、结论、参考等部分。
        2. 内容详实，充分利用提供的子任务研究结果。
        3. 语言专业、流畅。
        4. 必须使用Markdown格式。
        5. 所有内容必须来自于提供的子任务研究结果，不得使用任何未出现的内容，同时必要的时候加入具体来源，使用数据中的title和source。

        以下是各子任务的研究结果：
        {context}
        
        请撰写最终报告：只返回具体内容，不要包含任何多余的说明。"""
    ).format_prompt(topic=topic, context=context_str)

    response = llm.invoke(prompt)

    return {"final_report": response}


def assign_workers(state: ResearchState):
    print("为每个子任务分配研究工作者...")

    return [
        Send("research_worker", {"research_topic": state["topic"], "subtask": s})
        for s in state["subtasks"]
    ]


def create_research_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner_node)
    graph.add_node("plan_human_feedback", plan_human_feedback)
    graph.add_node("assign_workers", assign_workers)
    graph.add_node("research_worker", build_research_worker_subgraph())
    graph.add_node("synthesizer", synthesizer)
    graph.add_node("plan_feedback_router", plan_feedback_router)

    graph.add_edge(START, "planner")
    # graph.add_edge(START, "plan_human_feedback")

    graph.add_conditional_edges(
        "plan_feedback_router",
        assign_workers,
        ["research_worker"],
    )

    graph.add_edge("research_worker", "synthesizer")
    graph.add_edge("synthesizer", END)

    checkpointer = InMemorySaver()
    return graph.compile(
        checkpointer=checkpointer,
    )


def make_fake_data():
    data = [
        ResearchSubtask(
            name='梳理遥感影像变化检测的基本原理与技术框架',
            question='遥感影像变化检测的核心原理是什么？其主要技术框架包括哪些组成部分？',
            deliverable='一份关于遥感影像变化检测基本原理与技术框架的综述文档，涵盖监督学习、非监督学习、深度学习等主流方法的分类与特点。',
        ),
        ResearchSubtask(
            name='分析近年来深度学习在变化检测中的应用进展',
            question='深度学习如何提升遥感影像变化检测的性能？当前主流模型（如U-Net、Transformer、Siamese网络）有哪些创新点和局限性？',
            deliverable='一篇深度学习模型在遥感变化检测中应用的对比分析报告，包含典型模型结构、性能指标及适用场景。',
        ),
        ResearchSubtask(
            name='总结多源遥感数据融合对变化检测的影响',
            question='如何利用多时相、多光谱、雷达（SAR）等多源数据提升变化检测精度？不同数据类型之间的融合策略有哪些？',
            deliverable='一份多源遥感数据融合策略的技术综述，包括数据配准、特征提取、决策级融合等关键技术环节。',
        ),
        ResearchSubtask(
            name='评估现有变化检测算法在实际应用场景中的表现',
            question='在城市扩张、森林砍伐、灾害监测等典型场景中，当前主流算法的表现如何？存在哪些挑战？',
            deliverable='一份基于真实案例的应用评估报告，列出各算法在不同场景下的准确率、召回率及鲁棒性表现。',
        ),
        ResearchSubtask(
            name='识别当前研究的瓶颈与未来发展方向',
            question='当前遥感影像变化检测面临的主要技术瓶颈是什么？未来可能的发展方向（如自监督学习、小样本学习、可解释性AI）有哪些？',
            deliverable='一份关于研究瓶颈与未来趋势的前瞻性分析报告，提出3-5个值得深入探索的研究课题。',
        ),
    ]
    '''data = [
        ResearchSubtask(
            name='梳理遥感影像变化检测的基本原理与技术框架',
            question='遥感影像变化检测的核心原理是什么？其主要技术框架包括哪些组成部分？',
            deliverable='一份关于遥感影像变化检测基本原理与技术框架的综述文档，涵盖监督学习、非监督学习、深度学习等主流方法的分类与特点。',
        ),
        ResearchSubtask(
            name='分析近年来深度学习在变化检测中的应用进展',
            question='深度学习如何提升遥感影像变化检测的性能？当前主流模型（如U-Net、Transformer、Siamese网络）有哪些创新点和局限性？',
            deliverable='一篇深度学习模型在遥感变化检测中应用的对比分析报告，包含典型模型结构、性能指标及适用场景。',
        ),
    ]'''
    return data


def run_research(topic: str) -> str:
    config = {
        "configurable": {
            "thread_id": "1",
        }
    }
    app = create_research_graph()

    # data = make_fake_data()
    data = None

    result = app.invoke({'topic': topic, "subtasks": data}, config=config)

    flag = 0

    while result.get("__interrupt__"):
        print("处理中断，继续执行...")

        interrupt_detail = result["__interrupt__"][0].value
        print(interrupt_detail['instructions'])
        print("当前子任务列表:")
        for idx, subtask in enumerate(interrupt_detail['plan']):
            print(f"{idx+1}. {subtask.name}:")
            print(f"   关键问题: {subtask.question}")
            print(f"   期望交付: {subtask.deliverable}")

        input_data = input("请提供所需的输入信息: ")
        if input_data == "ok":
            print("用户批准子任务列表，继续执行...")
            flag = 1
            break
        else:
            print("收到用户建议，重新规划子任务列表...")
            human_response = Command(
                resume={"approve": False, "suggestions": input_data}
            )
            result = app.invoke(human_response, config=config)

    if flag == 1:
        human_response = Command(resume={"approve": True})
        result = app.invoke(human_response, config=config)

    # result = app.invoke(human_response, config=config)
    return result["final_report"]


if __name__ == "__main__":
    print("基于LangGraph的DeepResearch系统启动")
    # topic = input("请输入研究主题: ").strip()
    topic = "气候变化对中国农业的影响"
    print("正在执行多阶段研究流程，请稍候...\n")

    report = run_research(topic)

    print("研究报告:")
    # print(report)
    with open(
        "./deepresearch/src/research_report.md",
        "w",
        encoding="utf-8",
    ) as f:
        f.write(report.content)
