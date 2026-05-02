"""
Smart Assistant - 基于 LangChain ReAct Agent
"""
from typing import List, Optional, Union
from langchain_core.tools import BaseTool
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage

from memory.history import get_conversation_history, ConversationHistory
from memory.light_memory import LightMemory, create_light_memory


class SmartAssistantAgent:
    """
    智能助手 Agent - 基于 LangChain ReAct Agent
    """

    def __init__(
        self,
        llm: BaseChatModel,
        tools: List[BaseTool],
        system_prompt: Optional[str] = None,
        max_turns: int = 10,
        verbose: bool = False,
        memory_type: str = "light",
        max_memory_messages: int = 15,
        user_id: str = "default"
    ):
        self.llm = llm
        self.tools = tools
        self.max_turns = max_turns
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

        if system_prompt is None:
            prompt = hub.pull("hwchase17/react")
        else:
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                MessagesPlaceholder(variable_name="chat_history", optional=True),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])

        self.agent = create_react_agent(
            llm=llm,
            tools=tools,
            prompt=prompt,
            max_iterations=max_turns
        )

        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=tools,
            verbose=verbose,
            max_iterations=max_turns,
            handle_parsing_errors=True,
            early_stopping_method="generate"
        )

    def reset_history(self) -> None:
        self.memory.clear()

    def set_preference(self, key: str, value):
        if isinstance(self.memory, LightMemory):
            self.memory.set_preference(key, value)

    def get_preference(self, key: str, default=None):
        if isinstance(self.memory, LightMemory):
            return self.memory.get_preference(key, default)
        return default

    def chat(self, user_input: str, verbose: bool = None) -> str:
        verbose = verbose if verbose is not None else self.verbose

        self.memory.add_user(user_input)
        chat_history = self.memory.get_messages()

        try:
            result = self.agent_executor.invoke(
                {
                    "input": user_input,
                    "chat_history": chat_history
                },
                {"verbose": verbose}
            )

            response = result["output"]
            self.memory.add_ai(response)
            return response

        except Exception as e:
            return f"抱歉，处理您的问题时出现错误: {str(e)}"

    def chat_stream(self, user_input: str, verbose: bool = None):
        verbose = verbose if verbose is not None else self.verbose

        self.memory.add_user(user_input)
        chat_history = self.memory.get_messages()

        try:
            result = self.agent_executor.invoke({
                "input": user_input,
                "chat_history": chat_history
            })

            response = result["output"]

            for char in response:
                yield char

            self.memory.add_ai(response)

        except Exception as e:
            yield f"出错了: {str(e)}"

    def get_history(self) -> List:
        return self.memory.get_messages()

    def get_history_count(self) -> int:
        return len(self.memory)


def create_agent(
    llm: BaseChatModel,
    tools: List[BaseTool],
    system_prompt: Optional[str] = None,
    max_turns: int = 10,
    verbose: bool = False,
    memory_type: str = "light",
    max_memory_messages: int = 15,
    user_id: str = "default"
) -> SmartAssistantAgent:
    return SmartAssistantAgent(
        llm=llm,
        tools=tools,
        system_prompt=system_prompt,
        max_turns=max_turns,
        verbose=verbose,
        memory_type=memory_type,
        max_memory_messages=max_memory_messages,
        user_id=user_id
    )
