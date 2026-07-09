
import requests


class OllamaLLM:
    def __init__(
        self,
        model_name="deepseek-r1:7b",
        base_url="http://localhost:11434"
    ):
        self.model_name = model_name
        self.base_url = base_url
        self.generate_url = f"{self.base_url}/api/generate"

    # -------------------------------------------------
    # Generate Response
    # -------------------------------------------------

    def generate(self, prompt):
        if not prompt:
            return "Prompt is empty."

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False
        }

        try:
            response = requests.post(
                self.generate_url,
                json=payload,
                timeout=120
            )

            response.raise_for_status()

            data = response.json()

            return data.get("response", "No response generated.")

        except requests.exceptions.ConnectionError:
            return (
                "Ollama is not running. Please start Ollama first using:\n"
                "ollama serve"
            )

        except requests.exceptions.Timeout:
            return "Ollama request timed out. Try again with a shorter prompt."

        except requests.exceptions.RequestException as e:
            return f"Ollama request error: {e}"

    # -------------------------------------------------
    # Generate With Options
    # -------------------------------------------------

    def generate_with_options(
        self,
        prompt,
        temperature=0.3,
        top_p=0.9,
        max_tokens=1000
    ):
        if not prompt:
            return "Prompt is empty."

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "num_predict": max_tokens
            }
        }

        try:
            response = requests.post(
                self.generate_url,
                json=payload,
                timeout=120
            )

            response.raise_for_status()

            data = response.json()

            return data.get("response", "No response generated.")

        except requests.exceptions.ConnectionError:
            return (
                "Ollama is not running. Please start Ollama first using:\n"
                "ollama serve"
            )

        except requests.exceptions.Timeout:
            return "Ollama request timed out. Try again with a shorter prompt."

        except requests.exceptions.RequestException as e:
            return f"Ollama request error: {e}"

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

            return {
                "status": True,
                "message": "Ollama is running.",
                "models": response.json().get("models", [])
            }

        except requests.exceptions.ConnectionError:
            return {
                "status": False,
                "message": "Ollama is not running."
            }

        except requests.exceptions.RequestException as e:
            return {
                "status": False,
                "message": str(e)
            }