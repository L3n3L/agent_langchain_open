"""
天气查询工具
"""
from langchain_core.tools import tool
import requests


@tool
def get_weather(city: str) -> str:
    """
    查询天气预报信息。

    当用户询问天气相关问题时使用，例如：
    - "北京今天天气怎么样"
    - "上海明天会下雨吗"
    - "广州未来一周气温"

    Args:
        city: 城市名称，例如 "北京"、"上海"、"广州"

    Returns:
        天气预报信息
    """
    try:
        url = f"https://wttr.in/{city}?format=j1"
        response = requests.get(url, timeout=10)
        data = response.json()

        current = data["current_condition"][0]
        temp_C = current["temp_C"]
        weather_desc = current["weatherDesc"][0]["value"]
        humidity = current["humidity"]
        wind_Kmph = current["windspeedKmph"]
        wind_dir = current["winddir16Point"]

        weather = data["weather"]
        today = weather[0]
        tomorrow = weather[1] if len(weather) > 1 else None

        result = f"""【{city}当前天气】
温度: {temp_C}°C
天气: {weather_desc}
湿度: {humidity}%
风速: {wind_Kmph}km/h ({wind_dir})

【今日预报】
白天: {today['hourly'][4]['weatherDesc'][0]['value']}
最高温度: {today['maxtempC']}°C
最低温度: {today['mintempC']}°C"""

        if tomorrow:
            result += f"""

【明日预报】
白天: {tomorrow['hourly'][4]['weatherDesc'][0]['value']}
最高温度: {tomorrow['maxtempC']}°C
最低温度: {tomorrow['mintempC']}°C"""

        return result

    except Exception as e:
        return f"查询天气失败: {str(e)}，请稍后重试"


@tool
def get_weather_forecast(city: str, days: int = 3) -> str:
    """
    查询未来几天的天气预报。

    Args:
        city: 城市名称
        days: 预报天数，默认3天，最多7天

    Returns:
        未来天气预报
    """
    try:
        days = min(days, 7)
        url = f"https://wttr.in/{city}?format=j1"
        response = requests.get(url, timeout=10)
        data = response.json()

        result = f"【{city}未来{days}天天气预报】\n"
        weather = data["weather"]

        for i in range(min(days, len(weather))):
            day_data = weather[i]
            date = day_data['date']
            max_temp = day_data['maxtempC']
            min_temp = day_data['mintempC']
            desc = day_data['hourly'][4]['weatherDesc'][0]['value']

            result += f"\n第{i+1}天 ({date}):\n"
            result += f"  天气: {desc}\n"
            result += f"  温度: {min_temp}°C ~ {max_temp}°C\n"

        return result.strip()

    except Exception as e:
        return f"查询天气预报失败: {str(e)}"
