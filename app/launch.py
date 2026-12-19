"""Открытие страницы после готовности сервера."""

import threading
import time
import webbrowser
from urllib.request import urlopen

import uvicorn

URL = "http://127.0.0.1:8765"


def open_page():
    for _ in range(90):
        try:
            with urlopen(URL + "/api/status", timeout=1) as response:
                if response.status == 200 and b'"actor_count"' in response.read():
                    webbrowser.open(URL)
                    return
        except OSError:
            pass
        time.sleep(0.5)


if __name__ == "__main__":
    threading.Thread(target=open_page, daemon=True).start()
    uvicorn.run("app.main:app", host="127.0.0.1", port=8765)
