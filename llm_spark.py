"""
星火 LLM - LangChain 自定义包装器
严格按照讯飞星火官方 API 文档实现
"""
from typing import Any, Generator, Optional, List, TYPE_CHECKING
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.callbacks import CallbackManagerForLLMRun
from openai import OpenAI
import json
import os

from config import SPARK_API_KEY, SPARK_BASE_URL, SPARK_MODEL


if TYPE_CHECKING:
    from langchain_core.tools import BaseTool


class SparkChatLLM(BaseChatModel):
    """
    星火大模型 LangChain 包装器
    支持：流式输出、Function Calling
    """

    api_key: str = SPARK_API_KEY
    base_url: str = SPARK_BASE_URL
    model: str = SPARK_MODEL
    temperature: float = 1.0
    max_tokens: int = 4096

    bound_tools: Optional[List[Any]] = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            http_client=None
        )

    @property
    def _llm_type(self) -> str:
        return "spark-chat"

    def _convert_message(self, message: BaseMessage) -> dict:
        """将 LangChain 消息转换为星火格式"""
        if isinstance(message, HumanMessage):
            return {"role": "user", "content": message.content}
        elif isinstance(message, AIMessage):
            if hasattr(message, 'additional_kwargs') and message.additional_kwargs.get('tool_calls'):
                tool_calls = message.additional_kwargs['tool_calls']
                return {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": tool_calls
                }
            return {"role": "assistant", "content": message.content}
        elif isinstance(message, ToolMessage):
            return {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": message.content
            }
        elif isinstance(message, SystemMessage):
            return {"role": "system", "content": message.content}
        else:
            return {"role": "user", "content": str(message.content)}

    def bind_tools(
        self,
        tools: List[Any],
        **kwargs: Any
    ) -> "SparkChatLLM":
        """绑定工具，返回新的实例"""
        new_instance = self.__class__(
            api_key=self.api_key,
            base_url=self.base_url,
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        new_instance.bound_tools = tools
        return new_instance

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """生成回复"""
        openai_messages = [self._convert_message(msg) for msg in messages]

        request_kwargs = {
            "model": self.model,
            "messages": openai_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }

        if self.bound_tools:
            tools = []
            for t in self.bound_tools:
                tool_dict = {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description.split('\n')[0] if t.description else "",
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "required": []
                        }
                    }
                }
                if hasattr(t, 'args_schema') and t.args_schema:
                    schema = t.args_schema
                    if hasattr(schema, 'model_fields'):
                        for name, field in schema.model_fields.items():
                            prop = {"type": "string"}
                            if hasattr(field, 'default') and field.default is not None:
                                prop["default"] = field.default
                            elif hasattr(field, 'default') and field.default is ...:
                                if name not in tool_dict["function"]["parameters"]["required"]:
                                    tool_dict["function"]["parameters"]["required"].append(name)
                            tool_dict["function"]["parameters"]["properties"][name] = prop
                tools.append(tool_dict)

            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = "auto"

        try:
            response = self._client.chat.completions.create(**request_kwargs)
        except Exception as e:
            if self.bound_tools and "tools" in request_kwargs:
                request_kwargs["tools"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description.split('\n')[0] if t.description else "",
                            "parameters": {"type": "object", "properties": {}, "required": []}
                        }
                    }
                    for t in self.bound_tools
                ]
                response = self._client.chat.completions.create(**request_kwargs)
            else:
                raise

        choice = response.choices[0]
        message = choice.message

        additional_kwargs = {}
        if message.tool_calls:
            additional_kwargs["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in message.tool_calls
            ]

        return ChatResult(
            generations=[ChatGeneration(
                message=AIMessage(content=message.content or "", additional_kwargs=additional_kwargs),
                generation_info={"finish_reason": choice.finish_reason}
            )]
        )

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Generator[ChatGeneration, None, None]:
        """流式生成"""
        openai_messages = [self._convert_message(msg) for msg in messages]

        request_kwargs = {
            "model": self.model,
            "messages": openai_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }

        if self.bound_tools:
            request_kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description.split('\n')[0] if t.description else "",
                        "parameters": {"type": "object", "properties": {}, "required": []}
                    }
                }
                for t in self.bound_tools
            ]
            request_kwargs["tool_choice"] = "auto"

        stream = self._client.chat.completions.create(**request_kwargs)

        full_content = ""
        for chunk in stream:
            delta = chunk.choices[0].delta

            if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                if run_manager:
                    run_manager.on_llm_new_token(delta.reasoning_content)

            content = delta.content if hasattr(delta, 'content') and delta.content else ""
            if content:
                full_content += content
                if run_manager:
                    run_manager.on_llm_new_token(content)

                yield ChatGeneration(
                    message=AIMessage(content=full_content),
                    generation_info={}
                )


def get_spark_llm(**kwargs) -> SparkChatLLM:
    """获取星火 LLM 实例"""
    return SparkChatLLM(**kwargs)
