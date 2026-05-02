"""
Self-Reflective Assistant - 带反思机制的智能助手
"""
from typing import List, Optional, Union
from langchain_core.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

from agent.smart_assistant import SmartAssistantAgent
from memory.history import get_conversation_history, ConversationHistory
from memory.light_memory import LightMemory, create_light_memory


REFLECTION_SYSTEM_PROMPT = """你是一个严格的质量审查专家。

任务：检查AI助手的回答是否满足用户需求。

请从以下几个维度审查回答质量：

1. **完整性**：是否回答了用户的全部问题？
2. **准确性**：是否有事实错误或误导性信息？
3. **有用性**：回答是否对用户有帮助？
4. **安全性**：是否有潜在风险或不当内容？

如果回答质量良好，请返回：[通过]
如果需要改进，请具体说明问题并返回：[需要改进] 原因：xxx"""

REFLECTION_RETRY_PROMPT = """原始回答存在以下问题：
{issues}

请重新生成回答，确保改进上述问题。"""


class SelfReflectiveAgent:
    """
    带反思机制的智能助手 Agent
    """

    def __init__(
        self,
        llm: BaseChatModel,
        tools: List[BaseTool],
        system_prompt: Optional[str] = None,
        max_turns: int = 10,
        max_reflections: int = 2,
        enable_reflection: bool = True,
        verbose: bool = False,
        memory_type: str = "light",
        max_memory_messages: int = 15,
        user_id: str = "default"
    ):
        self.llm = llm
        self.tools = tools
        self.max_turns = max_turns
        self.max_reflections = max_reflections
        self.enable_reflection = enable_reflection
        self.verbose = verbose
        self.memory_type = memory_type
        self.user_id = user_id

        if memory_type == "light":
            self.memory: Union[LightMemory, ConversationHistory] = create_light_memory(
                user_id=user_id,
                max_messages=max_memory_messages
            )
        else:
            self.memory = get_conversation_history()

        self.base_agent = SmartAssistantAgent(
            llm=llm,
            tools=tools,
            system_prompt=system_prompt,
            max_turns=max_turns,
            verbose=False,
            memory_type=memory_type,
            max_memory_messages=max_memory_messages,
            user_id=user_id
        )

        self.reflection_llm = llm
        self._setup_reflection_chain()

    def _setup_reflection_chain(self):
        self.reflection_prompt = ChatPromptTemplate.from_messages([
            ("system", REFLECTION_SYSTEM_PROMPT),
            ("human", "用户问题：{question}\n\nAI回答：{answer}"),
        ])

        self.retry_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个助手，负责根据反馈改进回答。"),
            ("human", "{retry_prompt}"),
        ])

    def _reflect(self, question: str, answer: str) -> tuple[bool, str]:
        if not self.enable_reflection:
            return True, ""

        chain = self.reflection_prompt | self.llm

        try:
            result = chain.invoke({
                "question": question,
                "answer": answer
            })

            feedback = result.content.strip()

            if "[通过]" in feedback:
                return True, ""
            elif "[需要改进]" in feedback:
                return False, feedback
            else:
                return True, ""

        except Exception as e:
            if self.verbose:
                print(f"[反思链执行失败: {e}]")
            return True, ""

    def _retry(self, question: str, issues: str) -> str:
        chain = self.retry_prompt | self.llm

        retry_message = f"用户问题：{question}\n\n{REFLECTION_RETRY_PROMPT.format(issues=issues)}"

        try:
            result = chain.invoke({
                "retry_prompt": retry_message
            })
            return result.content.strip()
        except Exception as e:
            if self.verbose:
                print(f"[重试失败: {e}]")
            return ""

    def chat(self, user_input: str, verbose: bool = None) -> str:
        verbose = verbose if verbose is not None else self.verbose

        self.memory.add_user(user_input)

        if verbose:
            print("[阶段1] 生成初始回答...")

        response = self.base_agent.chat(user_input)

        if not self.enable_reflection:
            self.memory.add_ai(response)
            return response

        for i in range(self.max_reflections):
            if verbose:
                print(f"[阶段2] 反思检查 ({i+1}/{self.max_reflections})...")

            passed, feedback = self._reflect(user_input, response)

            if passed:
                if verbose:
                    print("[反思结果] 回答通过")
                break

            if verbose:
                print(f"[反思结果] 需要改进: {feedback}")

            if verbose:
                print("[阶段3] 重新生成回答...")

            new_response = self._retry(user_input, feedback)

            if new_response:
                response = new_response
            else:
                if verbose:
                    print("[警告] 重试失败，保留原回答")
                break
        else:
            if verbose:
                print("[反思结果] 达到最大迭代次数")

        self.memory.add_ai(response)
        return response

    def chat_with_trace(self, user_input: str) -> dict:
        trace = {
            "question": user_input,
            "iterations": [],
            "final_answer": ""
        }

        self.memory.add_user(user_input)
        response = self.base_agent.chat(user_input)

        trace["iterations"].append({
            "step": 1,
            "answer": response,
            "reflection_result": None
        })

        for i in range(self.max_reflections):
            passed, feedback = self._reflect(user_input, response)

            trace["iterations"][-1]["reflection_result"] = {
                "passed": passed,
                "feedback": feedback
            }

            if passed:
                break

            new_response = self._retry(user_input, feedback)

            if new_response:
                response = new_response
                trace["iterations"].append({
                    "step": i + 2,
                    "answer": response,
                    "reflection_result": None
                })

        trace["final_answer"] = response
        self.memory.add_ai(response)
        return trace

    def reset_history(self) -> None:
        self.memory.clear()
        self.base_agent.reset_history()

    def get_history(self) -> List:
        return self.memory.get_messages()

    def set_preference(self, key: str, value):
        if isinstance(self.memory, LightMemory):
            self.memory.set_preference(key, value)

    def get_preference(self, key: str, default=None):
        if isinstance(self.memory, LightMemory):
            return self.memory.get_preference(key, default)
        return default

    def enable(self):
        self.enable_reflection = True

    def disable(self):
        self.enable_reflection = False


def create_reflective_agent(
    llm: BaseChatModel,
    tools: List[BaseTool],
    system_prompt: Optional[str] = None,
    max_turns: int = 10,
    max_reflections: int = 2,
    enable_reflection: bool = True,
    verbose: bool = False,
    memory_type: str = "light",
    max_memory_messages: int = 15,
    user_id: str = "default"
) -> SelfReflectiveAgent:
    return SelfReflectiveAgent(
        llm=llm,
        tools=tools,
        system_prompt=system_prompt,
        max_turns=max_turns,
        max_reflections=max_reflections,
        enable_reflection=enable_reflection,
        verbose=verbose,
        memory_type=memory_type,
        max_memory_messages=max_memory_messages,
        user_id=user_id
    )
