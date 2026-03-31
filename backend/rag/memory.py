from collections import deque


class ChatMemory:
    def __init__(self, max_history=6):
        self.history = deque(maxlen=max_history)

    def add(self, q: str, a: str):
        self.history.append((q, a))

    def get_context(self) -> str:
        return "\n".join([f"User: {q}\nAssistant: {a}" for q, a in self.history])

    def clear(self):
        self.history.clear()
