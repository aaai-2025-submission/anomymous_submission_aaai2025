# ------------- callbacks.py (new Async writer) -----------------------------
import atexit
import os
import queue
import threading
import uuid
from math import ceil

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_rank_info():
    return int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))


class AsyncBatchPredictionWriter(L.Callback):
    """
    Asynchronous, per‑rank writer for Lightning `predict` runs.

    • Non‑blocking:   the callback just drops a (filename, dict) job on a queue.
    • Shuts down cleanly at the end of the epoch / script.
    • `flush_every`   controls how many batches we coalesce in one .npz file.
    """

    def __init__(
        self,
        output_root: str,
        compress: bool = True,
        flush_every: int = 128,
        max_workers: int = 8,
    ):
        super().__init__()
        self.output_root = output_root
        self.compress = compress
        self.flush_every = flush_every
        self.max_workers = max_workers

        # --- runtime state ---
        self.rank_dir = None
        self._buf = []  # list of dicts waiting to be written
        self._tasks = queue.Queue()
        self._workers = []

    # ---------------- Lightning hooks --------------------------------------

    def setup(self, trainer, pl_module, stage: str | None = None, **kwargs):
        rank, _ = _get_rank_info()
        self.rank_dir = os.path.join(self.output_root, f"rank_{rank}")
        os.makedirs(self.rank_dir, exist_ok=True)

        for _ in range(self.max_workers):
            t = threading.Thread(target=self._worker, daemon=True)
            t.start()
            self._workers.append(t)

        atexit.register(self._final_flush)

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, *_):
        DNA_tokens, DNA_ids, X_batch, avl_vec, interval = batch
        to_numpy = {
            "recon_x": lambda x: (x.to(torch.float32) * 255).cpu().numpy().astype(np.uint8),
            "recon_emb": lambda x: torch.argmax(x, 1).cpu().numpy().astype(np.uint16),
            "latent_x": lambda x: x.cpu().numpy().astype(np.float16),
            "intervals": lambda x: x,  # already CPU/numpy
        }

        one_dict = {}
        for key, out in zip(to_numpy.keys(), outputs):
            if out is not None:
                one_dict[key] = to_numpy[key](out)

        # -------- buffering & async write ----------------------------------
        self._buf.append(one_dict)
        if len(self._buf) >= self.flush_every:
            self._submit_flush()

    def on_predict_epoch_end(self, *_) -> None:
        # make sure everything still in RAM gets flushed
        self._submit_flush()
        self._tasks.join()  # wait until all disk writes are done

    # ---------------- internal helpers -------------------------------------

    def _submit_flush(self):
        if self._buf:
            fn = os.path.join(self.rank_dir, f"{uuid.uuid4().hex}.npz")
            payload = self._buf
            self._buf = []
            self._tasks.put((fn, payload))

    def _worker(self):
        while True:
            fn, payload = self._tasks.get()
            if fn is None:  # poison pill
                self._tasks.task_done()
                break
            arrays = {f"{i}_{k}": v for i, d in enumerate(payload) for k, v in d.items()}
            if self.compress:
                np.savez_compressed(fn, **arrays)
            else:
                np.savez(fn, **arrays)
            self._tasks.task_done()

    def _final_flush(self):
        # called by atexit to stop threads gracefully
        self._submit_flush()
        for _ in self._workers:
            self._tasks.put((None, None))
        for t in self._workers:
            t.join()


# ---------------------------------------------------------------------------
