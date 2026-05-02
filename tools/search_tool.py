"""
联网搜索工具 - 使用 DuckDuckGo（免费，无需 API Key）
"""
from langchain_core.tools import tool
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper


_search = None


def get_search_engine():
    global _search
    if _search is None:
        _search = DuckDuckGoSearchAPIWrapper()
    return _search


@tool
def web_search(query: str, num_results: int = 5) -> str:
    """
    联网搜索工具，用于获取实时信息。

    当需要查询最新新闻、实时数据、网络资料时使用，例如：
    - 今天的天气情况
    - 最新科技新闻
    - 任何需要联网查询的内容

    Args:
        query: 搜索查询语句，建议用简洁的中文或英文
        num_results: 返回的结果数量，默认5条

    Returns:
        搜索结果摘要
    """
    try:
        search = get_search_engine()
        results = search.results(query, num_results)

        if not results:
            return "没有找到相关搜索结果"

        formatted_results = []
        for i, result in enumerate(results, 1):
            title = result.get("title", "")
            snippet = result.get("snippet", "")
            link = result.get("link", "")
            formatted_results.append(f"[{i}] {title}\n{snippet}\n来源: {link}")

        return "\n\n".join(formatted_results)

    except Exception as e:
        return f"搜索出错: {str(e)}"


@tool
def web_search_deep(query: str) -> str:
    """
    深度搜索工具，返回更详细的搜索结果。

    当需要更详细的搜索结果时使用，返回10条结果。

    Args:
        query: 搜索查询语句

    Returns:
        详细的搜索结果
    """
    try:
        search = get_search_engine()
        results = search.results(query, 10)

        if not results:
            return "没有找到相关搜索结果"

        formatted_results = []
        for i, result in enumerate(results, 1):
            title = result.get("title", "")
            snippet = result.get("snippet", "")
            link = result.get("link", "")
            formatted_results.append(f"[{i}] {title}\n{snippet}\n来源: {link}")

        return "\n\n".join(formatted_results)

    except Exception as e:
        return f"搜索出错: {str(e)}"
