"""
对话记忆模块 - 支持多轮对话历史
"""
from typing import List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.chat_history import BaseChatMessageHistory
from pydantic import BaseModel


class InMemoryChatHistory(BaseChatMessageHistory, BaseModel):
    """简单的内存对话历史"""
    messages: List[BaseMessage] = []

    def add_user_message(self, message: str) -> None:
        self.messages.append(HumanMessage(content=message))

    def add_ai_message(self, message: str) -> None:
        self.messages.append(AIMessage(content=message))

    def add_message(self, message: BaseMessage) -> None:
        self.messages.append(message)

    def clear(self) -> None:
        self.messages = []


class ConversationHistory:
    """
    对话历史管理器
    支持：多轮对话记忆、对话摘要（可选）、最大长度限制
    """

    def __init__(self, max_messages: int = 20):
        self.history = InMemoryChatHistory()
        self.max_messages = max_messages

    def add_user(self, message: str) -> None:
        self.history.add_user_message(message)
        self._trim_if_needed()

    def add_ai(self, message: str) -> None:
        self.history.add_ai_message(message)
        self._trim_if_needed()

    def add_message(self, role: str, content: str) -> None:
        if role == "user":
            self.history.add_user_message(content)
        elif role == "assistant":
            self.history.add_ai_message(content)
        else:
            self.history.add_message(AIMessage(content=content))
        self._trim_if_needed()

    def get_messages(self) -> List[BaseMessage]:
        return self.history.messages

    def clear(self) -> None:
        self.history.clear()

    def _trim_if_needed(self) -> None:
        if len(self.history.messages) > self.max_messages:
            system_messages = [m for m in self.history.messages if isinstance(m, SystemMessage)]
            other_messages = [m for m in self.history.messages if not isinstance(m, SystemMessage)]
            other_messages = other_messages[-self.max_messages:]
            self.history.messages = system_messages + other_messages

    def __len__(self) -> int:
        return len(self.history.messages)


_global_history = None


def get_conversation_history() -> ConversationHistory:
    global _global_history
    if _global_history is None:
        _global_history = ConversationHistory()
    return _global_history
