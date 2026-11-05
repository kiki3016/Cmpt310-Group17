import re


class Tokenizer:

    _WORD = re.compile(r"[a-z0-9]+")

    def tokenize(self, text: str) -> list[str]:
        # drops apostrophes first so don't stays one word
        return self._WORD.findall(text.lower().replace("'", ""))
