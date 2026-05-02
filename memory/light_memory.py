"""
轻量级记忆管理 - 适配云函数部署
"""
from typing import List, Dict, Optional
import json
import os
from datetime import datetime


class LightMemory:
    """
    轻量级记忆 - 适配云函数/单机部署
    """

    def __init__(self, user_id: str = "default", max_messages: int = 15):
        self.user_id = user_id
        self.max_messages = max_messages
        self.summary = ""
        self.messages: List[Dict] = []

        self.pref_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_data")
        self.pref_path = os.path.join(self.pref_dir, f"{user_id}_pref.json")
        self.preferences: Dict = self._load_preferences()

    def add_user(self, content: str):
        self.messages.append({
            "role": "user",
            "content": content,
            "time": datetime.now().isoformat()
        })
        self._auto_cleanup()

    def add_ai(self, content: str):
        self.messages.append({
            "role": "assistant",
            "content": content,
            "time": datetime.now().isoformat()
        })
        self._auto_cleanup()

    def _auto_cleanup(self):
        if len(self.messages) > self.max_messages:
            keep_count = self.max_messages // 2
            old_messages = self.messages[:-keep_count]
            self.messages = self.messages[-keep_count:]
            self._simple_summarize(old_messages)

    def _simple_summarize(self, old_messages: List[Dict]):
        user_contents = [m['content'] for m in old_messages if m['role'] == 'user']
        if user_contents:
            first = user_contents[0][:40]
            last = user_contents[-1][:40]

            if self.summary:
                self.summary = f"{self.summary} | {last}"
            else:
                self.summary = f"{first} → {last}"

    def set_preference(self, key: str, value):
        self.preferences[key] = value
        self._save_preferences()

    def get_preference(self, key: str, default=None):
        return self.preferences.get(key, default)

    def _load_preferences(self) -> Dict:
        try:
            os.makedirs(self.pref_dir, exist_ok=True)
            if os.path.exists(self.pref_path):
                with open(self.pref_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception:
            pass
        return {}

    def _save_preferences(self):
        try:
            os.makedirs(self.pref_dir, exist_ok=True)
            with open(self.pref_path, 'w', encoding='utf-8') as f:
                json.dump(self.preferences, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def get_context(self) -> str:
        parts = []

        if self.summary:
            parts.append(f"[会话摘要] {self.summary}")

        if self.preferences:
            prefs_str = ", ".join([f"{k}={v}" for k, v in self.preferences.items()])
            parts.append(f"[用户偏好] {prefs_str}")

        for m in self.messages:
            parts.append(f"[{m['role']}] {m['content']}")

        return "\n".join(parts)

    def get_messages(self):
        from langchain_core.messages import HumanMessage, AIMessage

        result = []
        for m in self.messages:
            if m['role'] == 'user':
                result.append(HumanMessage(content=m['content']))
            else:
                result.append(AIMessage(content=m['content']))
        return result

    def clear(self):
        self.messages = []
        self.summary = ""

    def __len__(self):
        return len(self.messages)


_global_memory: Optional[LightMemory] = None


def get_light_memory(user_id: str = "default") -> LightMemory:
    global _global_memory
    if _global_memory is None:
        _global_memory = LightMemory(user_id=user_id)
    return _global_memory


def create_light_memory(user_id: str = "default", max_messages: int = 15) -> LightMemory:
    return LightMemory(user_id=user_id, max_messages=max_messages)
