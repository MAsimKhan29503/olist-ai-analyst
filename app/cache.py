import hashlib
import re


class QueryCache:
    """In-memory cache. Keys include a fingerprint of the prompt, so changing
    the semantic layer automatically makes old entries unreachable."""

    def __init__(self, prompt_text, max_items=1000):
        self._fingerprint = hashlib.sha256(prompt_text.encode()).hexdigest()[:12]
        self._items = {}
        self.max_items = max_items
        self.hits = 0
        self.misses = 0

    def key(self, question):
        text = re.sub(r"\s+", " ", question.strip().lower()).rstrip("?!. ")
        return f"{self._fingerprint}:{text}"

    def get(self, key):
        if key in self._items:
            self.hits += 1
            return self._items[key]
        self.misses += 1
        return None

    def put(self, key, result):
        if len(self._items) >= self.max_items:
            self._items.pop(next(iter(self._items)))
        self._items[key] = result