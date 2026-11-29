import queue
import threading

import numpy as np
import torch


def shard_files(act_dir):
    files = sorted(act_dir.glob("acts_*.npy"))
    assert files, f"no shards in {act_dir}: run run.cache_activations first"
    return files


def load_all(act_dir, device):
    return torch.cat(
        [torch.from_numpy(np.load(f)).to(device, non_blocking=True) for f in shard_files(act_dir)]
    )


class ActivationBuffer:
    def __init__(
        self, act_dir, batch_size, device, scale, buffer_tokens=8_000_000, refresh_every=200, seed=0
    ):
        self.files = shard_files(act_dir)
        self.batch_size, self.device, self.scale = batch_size, device, scale
        self.refresh_every = refresh_every
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        shapes = [np.load(f, mmap_mode="r").shape for f in self.files]
        self.d = shapes[0][1]
        self.slot_len = max(s[0] for s in shapes)
        total = sum(s[0] for s in shapes)
        n_slots = max(1, min(len(self.files), buffer_tokens // self.slot_len))
        self.fits = n_slots >= len(self.files)
        wide = np.load(self.files[0], mmap_mode="r").dtype == np.float32
        self.buf = torch.empty(
            n_slots * self.slot_len,
            self.d,
            dtype=torch.bfloat16 if wide else torch.float16,
            device=device,
        )
        self.lengths = torch.zeros(n_slots, device=device)
        self.order = list(self.rng.permutation(len(self.files)))
        for slot in range(n_slots):
            self._fill(slot, torch.from_numpy(np.load(self.files[self.order.pop(0)])))
        print(
            f"[buffer] {act_dir}: {total:,} tokens in {len(self.files)} shards; "
            f"{n_slots} on GPU ({self.buf.numel() * 2 / 2**30:.1f} GB)"
            f"{'' if self.fits else ', streaming the rest'}"
        )
        if not self.fits:
            self.incoming = queue.Queue(maxsize=2)
            threading.Thread(target=self._read_shards, daemon=True).start()
            self.next_slot = 0

    def _fill(self, slot, x):
        n = x.shape[0]
        self.buf[slot * self.slot_len : slot * self.slot_len + n].copy_(x, non_blocking=True)
        self.lengths[slot] = n

    def _read_shards(self):
        while True:
            if not self.order:
                self.order = list(self.rng.permutation(len(self.files)))
            x = torch.from_numpy(np.load(self.files[self.order.pop(0)]))
            if torch.cuda.is_available():
                x = x.pin_memory()
            self.incoming.put(x)

    def __iter__(self):
        step = 0
        while True:
            if not self.fits and step % self.refresh_every == 0 and step > 0:
                try:
                    self._fill(self.next_slot, self.incoming.get_nowait())
                    self.next_slot = (self.next_slot + 1) % len(self.lengths)
                except queue.Empty:
                    pass
            slot = torch.multinomial(
                self.lengths, self.batch_size, replacement=True, generator=self.gen
            )
            row = (
                torch.rand(self.batch_size, device=self.device, generator=self.gen)
                * self.lengths[slot]
            ).long()
            yield self.buf[slot * self.slot_len + row].float() * self.scale
            step += 1
