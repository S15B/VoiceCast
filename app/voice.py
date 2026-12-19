"""Извлечение признаков голоса и классификация коротких реплик."""

from io import BytesIO
from math import gcd
from pathlib import Path

import soundfile as sf
import torch
from hyperpyyaml import load_hyperpyyaml
from scipy.signal import resample_poly
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PLAYER_MODEL = ROOT / "models/voicecast_v2"
MAX_SIZE = 15 * 1024 * 1024


def decode(raw):
    if len(raw) > MAX_SIZE:
        raise ValueError("Размер файла превышает 15 МБ.")
    try:
        with sf.SoundFile(BytesIO(raw)) as audio:
            rate = audio.samplerate
            if audio.format not in {"WAV", "WAVEX", "MP3", "FLAC"}:
                raise ValueError("Выберите WAV, MP3 или FLAC.")
            if audio.channels > 2 or not 8000 <= rate <= 96000:
                raise ValueError("Ожидается моно или стерео, 8–96 кГц.")
            if not rate <= len(audio) <= 30 * rate:
                raise ValueError("Выберите фрагмент от 1 до 30 секунд.")
            data = audio.read(30 * rate, dtype="float32", always_2d=True).mean(axis=1)
    except sf.SoundFileError as exc:
        raise ValueError("Не удалось прочитать аудиофайл.") from exc
    divisor = gcd(rate, 16000)
    x = torch.from_numpy(resample_poly(data, 16000 // divisor, rate // divisor))
    if len(x) < 16000 or not torch.isfinite(x).all() or x.abs().max() < 1e-5:
        raise ValueError("Слишком короткая запись, повреждённый звук или тишина.")
    return x


class Encoder:
    def __init__(self, model_dir=PLAYER_MODEL):
        torch.set_num_threads(4)
        model_dir = Path(model_dir).resolve()
        with (model_dir / "hyperparams.yaml").open(encoding="utf8") as stream:
            params = load_hyperpyyaml(stream, {"pretrained_path": model_dir.as_posix()})
        self.net = params["embedding_model"].eval()
        self.net.load_state_dict(torch.load(model_dir / "embedding_model.ckpt",
                                            map_location="cpu", weights_only=True))
        self.features = params["compute_features"]
        self.norm = params["mean_var_norm"]

    @torch.no_grad()
    def __call__(self, x):
        lengths = torch.ones(1)
        features = self.norm(self.features(x.unsqueeze(0)), lengths)
        vector = self.net(features, lengths).flatten()
        if not torch.isfinite(vector).all() or vector.norm() == 0:
            raise ValueError("Не удалось выделить признаки голоса.")
        return F.normalize(vector, dim=0)


def rank(names, scores):
    return sorted([{"name": name, "score": score} for name, score in zip(names, scores.tolist())],
                  key=lambda item: item["score"], reverse=True)
