"""Per-domain memory queue of extra InfoNCE negatives (MoCo / XBM style).

The logic is GalaxyCLIP-2D's queue (commit 12d8db8, GalaxyCLIPMultiDomain.enqueue /
set_queue_size / queue_negatives), moved out of the model class into a standalone
object so any encoder can use it. Behaviour is unchanged:

* read the negatives BEFORE enqueuing the current batch, so a batch never sees its
  own positives as queued negatives;
* under DDP, enqueue the all-gathered embeddings so every rank holds the same queue;
* the queue is not checkpointed -- it refills within K / global_batch steps after a
  resume;
* grow it gradually (queue_size_at_epoch in training.py): a single large jump
  collapsed retrieval in the 2D runs.
"""
from __future__ import annotations

import torch


class EmbeddingQueue:
    def __init__(self, domains: list[str], queue_size: int = 0):
        self.domains = list(domains)
        self.queue_size = int(queue_size)
        self._queue = None          # (n_domains, K, embed_dim), lazily created
        self._queue_ptr = 0
        self._queue_filled = 0

    def enqueue(self, embeddings: dict[str, torch.Tensor]) -> None:
        """Push a batch of embeddings into the per-domain circular queue (detached)."""
        if self.queue_size <= 0 or not embeddings:
            return
        ref = next(iter(embeddings.values()))
        if self._queue is None:
            self._queue = torch.zeros(len(self.domains), self.queue_size,
                                      ref.size(1), device=ref.device,
                                      dtype=ref.dtype)
        b = min(ref.size(0), self.queue_size)
        idx = (torch.arange(b, device=ref.device) + self._queue_ptr) % self.queue_size
        for i, d in enumerate(self.domains):
            if d in embeddings:
                self._queue[i].index_copy_(
                    0, idx, embeddings[d][-b:].detach().to(self._queue.dtype))
        self._queue_ptr = int((self._queue_ptr + b) % self.queue_size)
        self._queue_filled = int(min(self._queue_filled + b, self.queue_size))

    @torch.no_grad()
    def set_queue_size(self, new_size: int) -> bool:
        """Resize in place, keeping the entries already held. True if the size changed."""
        new_size = int(new_size)
        if new_size == self.queue_size:
            return False
        if self._queue is None:          # not allocated yet -> just record it
            self.queue_size = new_size
            return True
        keep = min(self._queue_filled, new_size)
        old = self._queue
        self._queue = torch.zeros(len(self.domains), new_size, old.size(2),
                                  device=old.device, dtype=old.dtype)
        if keep:
            self._queue[:, :keep] = old[:, :keep]
        self.queue_size = new_size
        self._queue_filled = keep
        self._queue_ptr = keep % new_size if new_size else 0
        return True

    def negatives(self) -> dict[str, torch.Tensor]:
        """{domain: (n_valid, D)} extra negatives; empty when off / not yet filled."""
        if self.queue_size <= 0 or self._queue is None or self._queue_filled == 0:
            return {}
        n = self._queue_filled
        return {d: self._queue[i, :n] for i, d in enumerate(self.domains)}


class GalaxyQueue:
    """The 3D trainer's memory queue (train_clip.py): the embeddings of the last K training galaxies, detached, one
    row per galaxy holding all its modalities, with which modalities each galaxy has and who it is. The rules above
    still hold (read the negatives before pushing the batch, nothing checkpointed, grow it gradually); what is added
    is for the 3D data:

    * a galaxy that lacks a modality is no negative in it (the batch's per-modality mask);
    * every row keeps the galaxy's identity, so the loss can leave out a galaxy's own earlier embedding: the training
      set is small (18,182 galaxies in Stage F), so once K is a sizeable share of an epoch the queue often still holds
      the galaxy from its previous pass, and as a negative that would push it away from its own partner;
    * and its z=0 descendant (lineage, -1 = unknown), which its other snapshots ("twins") share.

    Rows are filled from 0 up until the queue is full, then overwritten oldest first.
    """

    def __init__(self, modalities):
        self.modalities = tuple(modalities)
        self.size = self.filled = self.ptr = 0
        self.emb = self.valid = self.ids = self.lineage = None    # (n_mod, K, D) float32, (K, n_mod) bool, (K,), (K,)

    @torch.no_grad()
    def resize(self, k: int) -> bool:
        """Hold up to k galaxies from now on, keeping the newest min(filled, k) rows. True if the size changed."""
        k = max(int(k), 0)
        if k == self.size:
            return False
        if self.emb is None or k == 0 or self.filled == 0:
            self.size, self.filled, self.ptr = k, 0, 0
            self.emb = self.valid = self.ids = self.lineage = None
            return True
        if self.filled < self.size:                                   # not wrapped yet: rows 0.. in push order
            order = torch.arange(self.filled)
        else:                                                         # full: the oldest row is at ptr
            order = (torch.arange(self.size) + self.ptr) % self.size
        keep = order[max(len(order) - k, 0):].to(self.emb.device)
        n = len(keep)
        emb = self.emb.new_zeros(self.emb.size(0), k, self.emb.size(2))
        emb[:, :n] = self.emb[:, keep]
        valid = self.valid.new_zeros(k, self.valid.size(1))
        valid[:n] = self.valid[keep]
        ids, lineage = self.ids.new_full((k,), -1), self.lineage.new_full((k,), -1)
        ids[:n], lineage[:n] = self.ids[keep], self.lineage[keep]
        self.emb, self.valid, self.ids, self.lineage = emb, valid, ids, lineage
        self.size, self.filled, self.ptr = k, n, n % k
        return True

    @torch.no_grad()
    def push(self, emb: dict[str, torch.Tensor], mask: torch.Tensor, ids: torch.Tensor,
             lineage: torch.Tensor) -> None:
        """Queue a batch: {modality: (B, D)} embeddings, the (B, n_modalities) mask in `modalities` order, and (B,)
        galaxy ids and lineages. A batch larger than the queue leaves its last K galaxies."""
        if self.size <= 0:
            return
        ref = emb[self.modalities[0]]
        if self.emb is None:
            dev = ref.device
            self.emb = torch.zeros(len(self.modalities), self.size, ref.size(1), device=dev)
            self.valid = torch.zeros(self.size, len(self.modalities), dtype=torch.bool, device=dev)
            self.ids = torch.full((self.size,), -1, dtype=torch.long, device=dev)
            self.lineage = torch.full((self.size,), -1, dtype=torch.long, device=dev)
        b = min(ref.size(0), self.size)
        idx = (torch.arange(b, device=ref.device) + self.ptr) % self.size
        for i, m in enumerate(self.modalities):
            self.emb[i, idx] = emb[m][-b:].detach().float()
        self.valid[idx] = mask[-b:].to(torch.bool)
        self.ids[idx] = ids[-b:].to(torch.long)
        self.lineage[idx] = lineage[-b:].to(torch.long)
        self.ptr = (self.ptr + b) % self.size
        self.filled = min(self.filled + b, self.size)

    def negatives(self) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """{modality: (embeddings (n, D), ids (n,), lineages (n,))} of the queued galaxies that have the modality;
        {} while the queue is off or empty."""
        if self.size <= 0 or self.filled == 0:
            return {}
        n, out = self.filled, {}
        for i, m in enumerate(self.modalities):
            v = self.valid[:n, i]
            out[m] = (self.emb[i, :n][v], self.ids[:n][v], self.lineage[:n][v])
        return out


class SogCLRState:
    """SogCLR's running normalizers (Yuan et al. 2022, "Small batch does not harm performance"; train_clip's `sogclr`):
    for every training galaxy and loss direction ("stars->dm", "dm->stars", ...), a moving average u of the batch
    estimate g^ = mean over the batch's negatives j of exp((s_ij - s_ii) / temperature), held as log u (NaN until the
    galaxy is first seen). multimodal.sogclr_info_nce_loss reads and updates it, train_clip checkpoints it.

    * Galaxies are found by their ids (train_clip.galaxy_ids, one per galaxy and snapshot); each new one gets a row.
    * `gamma` weighs each new estimate: u <- (1 - gamma) u + gamma g^ (a galaxy's first estimate is taken whole).
    * `n_negatives` is |S|, the negatives each galaxy has in the global loss (the training galaxies but itself): the
      positive's weight against them is 1 / |S| (in the batch's own InfoNCE it is 1 / (batch - 1)).

    Unlike the queue, no old embedding is ever used: only these scalars, one per galaxy and direction.
    """

    def __init__(self, gamma: float, n_negatives: int):
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        if n_negatives < 1:
            raise ValueError(f"n_negatives must be at least 1, got {n_negatives}")
        self.gamma, self.n_negatives = float(gamma), int(n_negatives)
        self.row_of: dict[int, int] = {}                 # galaxy id -> row
        self.log_u: dict[str, torch.Tensor] = {}         # direction -> (rows,) float32 log u, NaN = not seen yet

    def rows(self, ids: torch.Tensor) -> torch.Tensor:
        """The rows of these galaxy ids, giving the next free row to each id seen for the first time."""
        out = [self.row_of.setdefault(int(i), len(self.row_of)) for i in ids.tolist()]
        return torch.tensor(out, dtype=torch.long, device=ids.device)

    @torch.no_grad()
    def get(self, key: str, rows: torch.Tensor) -> torch.Tensor:
        """log u of these rows for direction `key` (NaN where never set)."""
        u = self.log_u.get(key)
        if u is None or len(u) < len(self.row_of):
            grown = torch.full((max(len(self.row_of), 2 * (0 if u is None else len(u)), 1024),), float("nan"),
                               device=rows.device)
            if u is not None:
                grown[:len(u)] = u
            self.log_u[key] = u = grown
        return u[rows]

    @torch.no_grad()
    def put(self, key: str, rows: torch.Tensor, log_u: torch.Tensor) -> None:
        self.get(key, rows)                              # make sure the rows exist
        self.log_u[key][rows] = log_u.detach().float()

    def state_dict(self) -> dict:
        n = len(self.row_of)
        ids = torch.empty(n, dtype=torch.long)
        for i, r in self.row_of.items():
            ids[r] = i
        return {"gamma": self.gamma, "n_negatives": self.n_negatives, "ids": ids,
                "log_u": {k: v[:n].detach().cpu() for k, v in self.log_u.items()}}

    def load_state_dict(self, sd: dict, device=None) -> None:
        """Restore the rows and averages (gamma and n_negatives stay this object's, i.e. the run's config)."""
        self.row_of = {int(i): r for r, i in enumerate(sd["ids"].tolist())}
        self.log_u = {k: v.to(device) for k, v in sd["log_u"].items()}
