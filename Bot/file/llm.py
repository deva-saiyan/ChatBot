"""
llm.py
-----------------------------------
Ollama LLM Integration

Features:
1. Connect to Ollama
2. Generate responses
3. Generate with custom options
4. Detect timeout and empty responses
5. Check Ollama status
"""

import requests


class OllamaLLM:

    def __init__(
        self,
        model_name="deepseek-r1:7b",
        base_url="http://localhost:11434",
        timeout=600
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

        self.generate_url = (
            f"{self.base_url}/api/generate"
        )

    # -------------------------------------------------
    # Internal Request Function
    # -------------------------------------------------

    def _request(
        self,
        prompt,
        temperature=0.1,
        top_p=0.9,
        max_tokens=120
    ):
        if not prompt or not str(prompt).strip():
            return {
                "success": False,
                "answer": "",
                "error": "Prompt is empty."
            }

        payload = {
            "model": self.model_name,
            "prompt": str(prompt).strip(),
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "num_predict": max_tokens,
                "num_ctx": 2048
            }
        }

        try:
            response = requests.post(
                self.generate_url,
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

            data = response.json()

            answer = str(
                data.get("response", "")
            ).strip()

            if not answer:
                return {
                    "success": False,
                    "answer": "",
                    "error": (
                        "Ollama returned an empty "
                        "response."
                    )
                }

            return {
                "success": True,
                "answer": answer,
                "error": None,
                "model": data.get(
                    "model",
                    self.model_name
                ),
                "total_duration": data.get(
                    "total_duration"
                ),
                "load_duration": data.get(
                    "load_duration"
                ),
                "prompt_eval_count": data.get(
                    "prompt_eval_count"
                ),
                "eval_count": data.get(
                    "eval_count"
                )
            }

        except requests.exceptions.Timeout:
            return {
                "success": False,
                "answer": "",
                "error": (
                    "Ollama request timed out. "
                    "Reduce the context or use "
                    "a smaller model."
                )
            }

        except requests.exceptions.ConnectionError:
            return {
                "success": False,
                "answer": "",
                "error": (
                    "Ollama is not running. "
                    "Start it using: ollama serve"
                )
            }

        except requests.exceptions.HTTPError as error:
            error_message = (
                response.text.strip()
                if response.text
                else str(error)
            )

            return {
                "success": False,
                "answer": "",
                "error": (
                    f"Ollama HTTP error: "
                    f"{error_message}"
                )
            }

        except requests.exceptions.RequestException as error:
            return {
                "success": False,
                "answer": "",
                "error": (
                    f"Ollama request error: "
                    f"{error}"
                )
            }

        except ValueError:
            return {
                "success": False,
                "answer": "",
                "error": (
                    "Ollama returned invalid JSON."
                )
            }

    # -------------------------------------------------
    # Generate Response
    # -------------------------------------------------

    def generate(self, prompt):
        return self._request(
            prompt=prompt,
            temperature=0.1,
            top_p=0.9,
            max_tokens=120
        )

    # -------------------------------------------------
    # Generate With Options
    # -------------------------------------------------

    def generate_with_options(
        self,
        prompt,
        temperature=0.1,
        top_p=0.9,
        max_tokens=120
    ):
        return self._request(
            prompt=prompt,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens
        )

    # -------------------------------------------------
    # Check Ollama Status
    # -------------------------------------------------

    def check_status(self):
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=10
            )

            response.raise_for_status()

            models = response.json().get(
                "models",
                []
            )

            installed_models = [
                model.get("name", "")
                for model in models
            ]

            model_available = (
                self.model_name
                in installed_models
            )

            return {
                "status": True,
                "message": "Ollama is running.",
                "model_available": model_available,
                "selected_model": self.model_name,
                "models": installed_models
            }

        except requests.exceptions.ConnectionError:
            return {
                "status": False,
                "message": (
                    "Ollama is not running."
                ),
                "model_available": False,
                "models": []
            }

        except requests.exceptions.RequestException as error:
            return {
                "status": False,
                "message": str(error),
                "model_available": False,
                "models": []
            }