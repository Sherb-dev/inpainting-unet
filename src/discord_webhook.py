import requests
import os
import io
from dotenv import load_dotenv
class DiscordWebhook:
    def __init__(self, print_debug_response = False):
        load_dotenv()
        self._webhook_url = os.getenv("DISCORD_WEBHOOK_URL")
        self._print_debug_response = print_debug_response


    def send_error(self, e: str):
        payload = {
            "embeds": [{
                "title": "Errore Critico",
                "description": e,
                "color": 15158332  # Rosso
            }]
        }
        response = requests.post(self._webhook_url, json=payload)
        if self._print_debug_response:
            print(response)

    def send_success(self, e: str):
        payload = {
            "embeds": [{
                "title": "Avviso",
                "description": e,
                "color": 42320  # Verde
            }]
        }
        response = requests.post(self._webhook_url, json=payload)
        if self._print_debug_response:
            print(response)

    def send_image(self, e: str, img_buf: io.BytesIO):
        img_buf.seek(0)
        
        payload = {
            "content": e,
            "username": "Plot Bot",
        }
        files = {
            "file": ("grafico.png", img_buf, "image/png"),
        }

        response = requests.post(self._webhook_url, data=payload, files=files)
        response.raise_for_status()
        # print("Grafico inviato con successo! Status:", response.status_code)
