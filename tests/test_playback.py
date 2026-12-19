import unittest

from fastapi.testclient import TestClient

from app.main import app
from io import BytesIO

import numpy as np
import soundfile as sf


class PlaybackTests(unittest.TestCase):
    def test_default_model(self):
        with TestClient(app) as client:
            status = client.get("/api/status").json()
            self.assertEqual(status["model"], "ridge")
            self.assertEqual(status["encoder"], "ecapa_supcon")
            self.assertNotEqual(app.state.ridge["source_sha256"], app.state.ridge["encoder_sha256"])
            self.assertEqual(app.state.ridge["steps"], 80)
            self.assertEqual(len(app.state.ridge["names"]), 48)
            self.assertEqual(status["actor_count"], 48)
            self.assertEqual(client.post("/api/analyze", content=b"bad").status_code, 422)
            audio = BytesIO()
            sf.write(audio, np.sin(2 * np.pi * 220 * np.arange(32000) / 16000), 16000, format="WAV")
            result = client.post("/api/analyze", content=audio.getvalue()).json()
            self.assertEqual(len(result["actors"]), 5)
            self.assertTrue(0 < sum(a["probability"] for a in result["actors"]) <= 1)
