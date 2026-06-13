# -*- coding: utf-8 -*-
"""
embedder.py — плотные эмбеддинги: локально (sentence-transformers) или через API.

Два бэкенда, единый интерфейс (encode_docs / encode_queries):
  local — sentence-transformers на CPU (точные модели, в т.ч. deepvk/USER-bge-m3)
  api   — OpenRouter /embeddings (baai/bge-m3), быстро и дёшево, без GPU

Эмбеддинги всегда L2-нормируются (обязательно для косинусной метрики).

Реестр моделей (ключ → параметры):
  USER-bge-m3   local  deepvk/USER-bge-m3        (точный русский файн-тюн)
  LaBSE-en-ru   local  cointegrated/LaBSE-en-ru  (Baseline-1)
  mE5-large     local  intfloat/multilingual-e5-large (Baseline-2)
  bge-m3-api    api    baai/bge-m3 (OpenRouter)  (быстрый базовый bge-m3)
"""
from __future__ import annotations

import os
import time

import numpy as np

SEED = 42

MODELS: dict[str, dict] = {
    "USER-bge-m3": {"backend": "local", "hf": "deepvk/USER-bge-m3",
                    "query_prefix": "", "doc_prefix": "", "max_seq_length": 512,
                    "dim": 1024, "pooling": "cls"},
    "LaBSE-en-ru": {"backend": "local", "hf": "cointegrated/LaBSE-en-ru",
                    "query_prefix": "", "doc_prefix": "", "max_seq_length": 512,
                    "dim": 768, "pooling": "cls"},
    "mE5-large":   {"backend": "local", "hf": "intfloat/multilingual-e5-large",
                    "query_prefix": "query: ", "doc_prefix": "passage: ",
                    "max_seq_length": 512, "dim": 1024, "pooling": "mean"},
    "bge-m3-api":  {"backend": "api", "api_model": "baai/bge-m3",
                    "query_prefix": "", "doc_prefix": "", "dim": 1024},
}


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


# --------------------------------------------------------------------------- #
#  Локальный бэкенд (sentence-transformers)
# --------------------------------------------------------------------------- #
class Embedder:
    """sentence-transformers на CPU/GPU."""

    def __init__(self, model_key: str = "USER-bge-m3",
                 device: str | None = None, batch_size: int | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        # Устройство: env EMBED_DEVICE → аргумент → авто (cuda при наличии).
        if device is None:
            device = os.environ.get("EMBED_DEVICE") or (
                "cuda" if torch.cuda.is_available() else "cpu")
        on_gpu = device.startswith("cuda")

        if not on_gpu:
            threads = int(os.environ.get("TORCH_NUM_THREADS", "0")) or (os.cpu_count() or 4) // 2
            torch.set_num_threads(max(threads, 1))

        if batch_size is None:
            batch_size = int(os.environ.get("EMBED_BATCH", "64" if on_gpu else "32"))

        cfg = MODELS[model_key]
        self.model_key = model_key
        self.q_prefix = cfg["query_prefix"]
        self.d_prefix = cfg["doc_prefix"]
        self.batch_size = batch_size
        self.device = device
        print(f"[embedder:local] загрузка {cfg['hf']} на {device} (batch={batch_size}) …")
        self.model = SentenceTransformer(cfg["hf"], device=device)
        self.model.max_seq_length = cfg["max_seq_length"]
        if on_gpu and os.environ.get("EMBED_FP16", "1") == "1":
            self.model = self.model.half()        # fp16 на GPU: вдвое меньше VRAM, быстрее
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[embedder:local] готово, dim={self.dim}, device={device}")

    def _encode(self, texts, prefix, show_progress):
        if prefix:
            texts = [prefix + t for t in texts]
        emb = self.model.encode(texts, batch_size=self.batch_size,
                                normalize_embeddings=True, convert_to_numpy=True,
                                show_progress_bar=show_progress)
        return emb.astype(np.float32)

    def encode_docs(self, texts, show_progress=True):
        return self._encode(texts, self.d_prefix, show_progress)

    def encode_queries(self, texts, show_progress=False):
        return self._encode(texts, self.q_prefix, show_progress)


# --------------------------------------------------------------------------- #
#  API-бэкенд (OpenRouter /embeddings)
# --------------------------------------------------------------------------- #
class ApiEmbedder:
    """OpenRouter embeddings (OpenAI-совместимый эндпоинт)."""

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, model_key: str = "bge-m3-api", batch_size: int = 64,
                 max_retries: int = 10):
        from openai import OpenAI
        try:
            from dotenv import load_dotenv
            from pathlib import Path as _P
            # .env в корне проекта: PROJECT_ROOT или родитель embedder_docker
            root = os.environ.get("PROJECT_ROOT") or _P(__file__).resolve().parents[2]
            load_dotenv(_P(root) / ".env")
        except Exception:
            pass

        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY не задан (env или .env).")

        cfg = MODELS[model_key]
        self.model_key = model_key
        self.api_model = cfg["api_model"]
        self.q_prefix = cfg["query_prefix"]
        self.d_prefix = cfg["doc_prefix"]
        self.dim = cfg["dim"]
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.client = OpenAI(base_url=self.BASE_URL, api_key=key)
        print(f"[embedder:api] OpenRouter {self.api_model}, dim={self.dim}")

    def _embed_batch(self, batch: list[str]) -> np.ndarray:
        for attempt in range(self.max_retries):
            try:
                resp = self.client.embeddings.create(
                    model=self.api_model, input=batch)
                return np.array([d.embedding for d in resp.data], dtype=np.float32)
            except Exception as e:  # noqa: BLE001
                wait = min(2 ** attempt, 15)        # backoff с потолком 15с (сеть мигает)
                print(f"[embedder:api] ошибка ({e}); повтор через {wait}s "
                      f"[{attempt + 1}/{self.max_retries}]")
                time.sleep(wait)
        raise RuntimeError("OpenRouter embeddings: исчерпаны попытки")

    def _encode(self, texts, prefix, show_progress):
        if prefix:
            texts = [prefix + t for t in texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        batches = [texts[i:i + self.batch_size]
                   for i in range(0, len(texts), self.batch_size)]
        results: list = [None] * len(batches)
        workers = int(os.environ.get("EMBED_API_WORKERS", "6"))
        if workers > 1 and len(batches) > 1:        # параллельные запросы — быстрее, успеть до обрыва
            from concurrent.futures import ThreadPoolExecutor, as_completed
            rng = None
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(self._embed_batch, b): k for k, b in enumerate(batches)}
                it = as_completed(futs)
                if show_progress:
                    from tqdm import tqdm
                    it = tqdm(it, total=len(batches), desc="api-embed", unit="batch")
                for fut in it:
                    results[futs[fut]] = fut.result()
        else:
            for k, b in enumerate(batches):
                results[k] = self._embed_batch(b)
        return _l2_normalize(np.vstack(results))     # нормируем сами (для cosine)

    def encode_docs(self, texts, show_progress=True):
        return self._encode(texts, self.d_prefix, show_progress)

    def encode_queries(self, texts, show_progress=False):
        return self._encode(texts, self.q_prefix, show_progress)


# --------------------------------------------------------------------------- #
#  Локальный бэкенд на чистом transformers (без sentence-transformers/sklearn)
# --------------------------------------------------------------------------- #
def _detect_pooling(hf_id: str) -> str | None:
    """Читает 1_Pooling/config.json модели (sentence-transformers) → 'cls'|'mean'.
    None, если файла нет. Так пулинг точно совпадёт с тем, чем кодировались док-ты."""
    import json
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(hf_id, "1_Pooling/config.json")
        cfg = json.loads(open(path, encoding="utf-8").read())
        if cfg.get("pooling_mode_cls_token"):
            return "cls"
        if cfg.get("pooling_mode_mean_tokens"):
            return "mean"
    except Exception:
        return None
    return None


def _load_dense_layers(hf_id: str):
    """Загружает Dense-слои sentence-transformers (если есть, напр. у LaBSE):
    [(nn.Linear, activation_fn), …]. Применяются после пулинга, перед нормой —
    иначе эмбеддинги запросов не совпадут с документами."""
    import json
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download

    try:
        modules = json.loads(open(hf_hub_download(hf_id, "modules.json"), encoding="utf-8").read())
    except Exception:
        return []

    layers = []
    for m in modules:
        if not str(m.get("type", "")).endswith("models.Dense"):
            continue
        path = m["path"]
        cfg = json.loads(open(hf_hub_download(hf_id, f"{path}/config.json"), encoding="utf-8").read())
        lin = nn.Linear(cfg["in_features"], cfg["out_features"], bias=cfg.get("bias", True))
        # веса: пробуем safetensors, затем pytorch_model.bin
        sd = None
        try:
            from safetensors.torch import load_file
            sd = load_file(hf_hub_download(hf_id, f"{path}/model.safetensors"))
        except Exception:
            try:
                sd = torch.load(hf_hub_download(hf_id, f"{path}/pytorch_model.bin"),
                                map_location="cpu")
            except Exception:
                continue
        w = sd.get("linear.weight"); b = sd.get("linear.bias")
        if w is None:
            continue
        with torch.no_grad():
            lin.weight.copy_(w)
            if b is not None and lin.bias is not None:
                lin.bias.copy_(b)
        act_name = str(cfg.get("activation_function", "")).lower()
        act = torch.tanh if "tanh" in act_name else (
            torch.relu if "relu" in act_name else (lambda x: x))
        layers.append((lin.eval(), act))
    return layers


class TransformersEncoder:
    """AutoModel + пулинг (cls/mean) + L2-норма. Совместим по выходу с
    sentence-transformers для тех же моделей. Нужен там, где sentence-transformers
    недоступен (напр. sklearn заблокирован политикой Windows)."""

    def __init__(self, model_key: str, device: str | None = None,
                 batch_size: int | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        cfg = MODELS[model_key]
        if device is None:
            device = os.environ.get("EMBED_DEVICE") or (
                "cuda" if torch.cuda.is_available() else "cpu")
        if not device.startswith("cuda"):
            threads = int(os.environ.get("TORCH_NUM_THREADS", "0")) or (os.cpu_count() or 4) // 2
            torch.set_num_threads(max(threads, 1))

        self.model_key = model_key
        self.q_prefix = cfg["query_prefix"]
        self.d_prefix = cfg["doc_prefix"]
        # пулинг: точно как в sentence-transformers (из 1_Pooling/config.json модели),
        # иначе — значение из реестра. Гарантирует совместимость с эмбеддингами док-в.
        self.pooling = _detect_pooling(cfg["hf"]) or cfg.get("pooling", "cls")
        self.max_seq = cfg.get("max_seq_length", 512)
        self.batch_size = batch_size or int(os.environ.get("EMBED_BATCH", "16"))
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(cfg["hf"])
        self.model = AutoModel.from_pretrained(cfg["hf"]).to(device).eval()
        self.dim = self.model.config.hidden_size
        # Dense-слои (напр. у LaBSE: проекция + Tanh) — иначе несовпадение с док-ми
        self.dense_layers = [(lin.to(device), act) for lin, act in _load_dense_layers(cfg["hf"])]
        print(f"[embedder:transformers] {cfg['hf']} на {device}, pooling={self.pooling}, "
              f"dense={len(self.dense_layers)}")

    def _encode(self, texts, prefix, show_progress):
        import torch
        if prefix:
            texts = [prefix + t for t in texts]
        out = []
        rng = range(0, len(texts), self.batch_size)
        if show_progress:
            from tqdm import tqdm
            rng = tqdm(rng, desc="encode", unit="batch")
        for i in rng:
            batch = texts[i:i + self.batch_size]
            enc = self.tok(batch, padding=True, truncation=True,
                           max_length=self.max_seq, return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state
                if self.pooling == "mean":
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    emb = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
                else:                               # cls
                    emb = h[:, 0]
                for lin, act in self.dense_layers:  # Dense+активация (LaBSE)
                    emb = act(lin(emb))
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out.append(emb.cpu().numpy().astype(np.float32))
        return np.vstack(out) if out else np.zeros((0, self.dim), np.float32)

    def encode_docs(self, texts, show_progress=True):
        return self._encode(texts, self.d_prefix, show_progress)

    def encode_queries(self, texts, show_progress=False):
        return self._encode(texts, self.q_prefix, show_progress)


# --------------------------------------------------------------------------- #
#  Фабрика
# --------------------------------------------------------------------------- #
def make_embedder(model_key: str, **kwargs):
    if model_key not in MODELS:
        raise ValueError(f"Неизвестная модель: {model_key}. Доступно: {list(MODELS)}")
    backend = MODELS[model_key]["backend"]
    if backend == "api":
        return ApiEmbedder(model_key, **{k: v for k, v in kwargs.items()
                                         if k in ("batch_size", "max_retries")})
    local_kwargs = {k: v for k, v in kwargs.items() if k in ("device", "batch_size")}
    try:
        return Embedder(model_key, **local_kwargs)          # sentence-transformers
    except Exception as e:  # noqa: BLE001
        print(f"[embedder] sentence-transformers недоступен ({type(e).__name__}); "
              f"использую transformers-энкодер")
        return TransformersEncoder(model_key, **local_kwargs)


if __name__ == "__main__":
    import sys
    key = sys.argv[1] if len(sys.argv) > 1 else "USER-bge-m3"
    emb = make_embedder(key)
    v = emb.encode_docs(["Суд восстановил работника на работе."], show_progress=False)
    print(f"shape={v.shape} norm={np.linalg.norm(v[0]):.4f}")
