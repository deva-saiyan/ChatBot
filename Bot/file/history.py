"""
history.py
-----------------------------------
Chat History Manager

Features
--------
1. Store conversation history
2. Load history
3. Save history
4. Clear history
5. Limit memory
6. Export JSON
"""

import json
import os


class ChatHistory:

    def __init__(
        self,
        history_file="database/chat_history.json",
        max_messages=20
    ):

        self.history_file = history_file
        self.max_messages = max_messages

        os.makedirs(
            os.path.dirname(history_file),
            exist_ok=True
        )

        self.messages = []

        self.load()

    # -------------------------------------------------
    # User Message
    # -------------------------------------------------

    def add_user_message(self, message):

        self.messages.append({
            "role": "user",
            "content": message
        })

        self._trim()

    # -------------------------------------------------
    # Assistant Message
    # -------------------------------------------------

    def add_assistant_message(self, message):

        self.messages.append({
            "role": "assistant",
            "content": message
        })

        self._trim()

    # -------------------------------------------------
    # Generic Message
    # -------------------------------------------------

    def add_message(self, role, message):

        self.messages.append({
            "role": role,
            "content": message
        })

        self._trim()

    # -------------------------------------------------
    # Get History
    # -------------------------------------------------

    def get_history(self):

        return self.messages

    # -------------------------------------------------
    # Last N Messages
    # -------------------------------------------------

    def get_last_messages(self, n=10):

        return self.messages[-n:]

    # -------------------------------------------------
    # Clear
    # -------------------------------------------------

    def clear(self):

        self.messages = []

        self.save()

    # -------------------------------------------------
    # Save JSON
    # -------------------------------------------------

    def save(self):

        with open(
            self.history_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.messages,
                file,
                indent=4,
                ensure_ascii=False
            )

    # -------------------------------------------------
    # Load JSON
    # -------------------------------------------------

    def load(self):

        if not os.path.exists(self.history_file):
            return

        try:

            with open(
                self.history_file,
                "r",
                encoding="utf-8"
            ) as file:

                self.messages = json.load(file)

        except Exception:

            self.messages = []

    # -------------------------------------------------
    # Auto Trim
    # -------------------------------------------------

    def _trim(self):

        if len(self.messages) > self.max_messages:

            self.messages = self.messages[-self.max_messages:]

    # -------------------------------------------------
    # Total Messages
    # -------------------------------------------------

    def count(self):

        return len(self.messages)