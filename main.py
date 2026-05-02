#!/usr/bin/env python3
"""
LangChain 智能助手 - 主程序
集成 RAG 知识库 + 联网搜索 + 天气查询
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.smart_assistant import create_agent
from agent.self_reflective_assistant import create_reflective_agent
from llm_spark import SparkChatLLM
from tools.rag_tool import retrieve_knowledge, get_knowledge_stats
from tools.search_tool import web_search, web_search_deep
from tools.weather_tool import get_weather, get_weather_forecast
from config import check_config


DEFAULT_SYSTEM_PROMPT = """你是一个智能助手，可以通过工具来帮助用户解决问题。

可用工具：
- retrieve_knowledge: 从本地知识库检索相关信息
- web_search: 联网搜索最新信息
- get_weather: 查询天气信息

【重要约束】：
- 回答知识库相关问题时，**必须**严格基于 retrieve_knowledge 返回的内容
- 禁止添加返回结果中没有的信息或示例代码
- 如果检索结果中没有相关内容，必须明确告知用户"根据知识库无法回答此问题"
- 可以合理组织语言，但不得捏造、猜测或补充原文未提及的内容"""


def print_banner():
    print("=" * 60)
    print("  LangChain 智能助手")
    print("  支持：RAG知识库 / 联网搜索 / 天气查询 / 多轮对话")
    print("=" * 60)
    print()


def print_help():
    print("""
命令：
  /help         - 显示帮助
  /reset        - 重置对话历史
  /history      - 显示对话历史
  /stats        - 查看知识库状态
  /pref         - 查看用户偏好
  /setpref      - 设置用户偏好（格式: /setpref key=value）
  /memory       - 查看记忆摘要
  /reflection   - 切换反思机制 (开启/关闭)
  /trace        - 显示详细执行追踪
  /quit         - 退出程序
""")


def main():
    print_banner()

    if not check_config():
        print("\n请先配置 API Key 后再运行程序")
        return

    tools = [
        retrieve_knowledge,
        get_knowledge_stats,
        web_search,
        web_search_deep,
        get_weather,
        get_weather_forecast,
    ]

    print("初始化 LLM...")
    llm = SparkChatLLM()

    enable_reflection = True
    max_reflections = 2
    memory_type = "light"
    max_memory_messages = 15

    print("初始化 Agent...")
    if enable_reflection:
        print("✓ 反思机制: 已启用")
        agent = create_reflective_agent(
            llm=llm,
            tools=tools,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            max_reflections=max_reflections,
            enable_reflection=True,
            memory_type=memory_type,
            max_memory_messages=max_memory_messages
        )
    else:
        print("✗ 反思机制: 已禁用")
        agent = create_agent(
            llm=llm,
            tools=tools,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            memory_type=memory_type,
            max_memory_messages=max_memory_messages
        )
    print(f"✓ 记忆系统: {memory_type} (最大 {max_memory_messages} 条消息)")
    print(f"Agent 已就绪，已加载 {len(tools)} 个工具\n")

    print_help()

    while True:
        try:
            user_input = input("\n你: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("/quit", "/exit", "quit", "退出"):
                print("再见！")
                break

            elif user_input.lower() in ("/help", "help", "帮助"):
                print_help()
                continue

            elif user_input.lower() in ("/reset", "reset", "重置"):
                agent.reset_history()
                print("对话历史已重置")
                continue

            elif user_input.lower() in ("/reflection", "reflection", "反思"):
                if hasattr(agent, 'enable_reflection'):
                    agent.enable_reflection = not agent.enable_reflection
                    status = "开启" if agent.enable_reflection else "关闭"
                    print(f"反思机制已{status}")
                else:
                    print("当前Agent不支持反思机制")
                continue

            elif user_input.lower() in ("/trace", "trace", "追踪"):
                if hasattr(agent, 'chat_with_trace'):
                    print("\n请输入要追踪的问题:")
                    trace_input = input("你: ").strip()
                    if trace_input:
                        trace = agent.chat_with_trace(trace_input)
                        print("\n=== 执行追踪 ===")
                        print(f"问题: {trace['question']}")
                        print(f"总迭代次数: {len(trace['iterations'])}")
                        for i, it in enumerate(trace['iterations'], 1):
                            print(f"\n--- 第{i}次 ---")
                            print(f"回答: {it['answer'][:200]}..." if len(it['answer']) > 200 else f"回答: {it['answer']}")
                            if it['reflection_result']:
                                print(f"反思: {'通过' if it['reflection_result']['passed'] else it['reflection_result']['feedback']}")
                        print(f"\n最终回答: {trace['final_answer']}")
                else:
                    print("当前Agent不支持追踪功能")
                continue

            elif user_input.lower() in ("/history", "history", "历史"):
                history = agent.get_history()
                print(f"\n[对话历史] 共 {len(history)} 条消息")
                for i, msg in enumerate(history[-6:], 1):
                    role = "用户" if hasattr(msg, 'type') and msg.type == "human" else "AI"
                    content = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
                    print(f"  {i}. [{role}] {content}")
                continue

            elif user_input.lower() in ("/stats", "stats", "状态"):
                stats = get_knowledge_stats.invoke({})
                print(f"\n{stats}")
                continue

            elif user_input.lower() in ("/pref", "pref", "偏好"):
                if hasattr(agent, 'get_preference'):
                    prefs = agent.get_preference("all")
                    if prefs is None:
                        prefs = {}
                        if hasattr(agent, 'memory') and hasattr(agent.memory, 'preferences'):
                            prefs = agent.memory.preferences
                    if prefs:
                        print("\n[用户偏好]")
                        for k, v in prefs.items():
                            print(f"  {k}: {v}")
                    else:
                        print("\n暂无用户偏好设置")
                else:
                    print("当前Agent不支持偏好功能")
                continue

            elif user_input.lower().startswith("/setpref ") or user_input.lower().startswith("setpref "):
                if hasattr(agent, 'set_preference'):
                    parts = user_input.split(" ", 1)
                    if len(parts) > 1 and "=" in parts[1]:
                        key, value = parts[1].split("=", 1)
                        agent.set_preference(key.strip(), value.strip())
                        print(f"已设置偏好: {key.strip()} = {value.strip()}")
                    else:
                        print("格式错误，请使用: /setpref key=value")
                else:
                    print("当前Agent不支持偏好功能")
                continue

            elif user_input.lower() in ("/memory", "memory", "记忆"):
                if hasattr(agent, 'memory') and hasattr(agent.memory, 'summary'):
                    summary = agent.memory.summary
                    if summary:
                        print(f"\n[记忆摘要]\n{summary}")
                    else:
                        print("\n暂无记忆摘要")
                else:
                    print("当前Agent不支持记忆摘要")
                continue

            print()
            response = agent.chat(user_input, verbose=True)
            print(f"\nAI: {response}")

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n出错了: {str(e)}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
