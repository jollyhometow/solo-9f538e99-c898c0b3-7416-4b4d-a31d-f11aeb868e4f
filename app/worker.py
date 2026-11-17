"""Training worker: one independent CPU process holding one data shard.

Each worker is deployed as its own container with its own persistent volume
mounted at ``WORKER_DATA`` (default ``/data``). All durable state lives in a
single atomic bundle:

* ``task.json`` - the complete, self-consistent bundle
  ``{task_id, gen, round, w, v, rows}``

Why one bundle file (and never two separate shard/state files)?
---------------------------------------------------------------
A crash can land *between* any two disk writes. With separate files, a freshly
written shard could be paired with a previous task's parameters on restart, and
that half-written pairing must never feed a gradient computation. A single
atomic write (temp file + fsync + rename) makes the task identity, the shard,
the parameters/momentum and the persisted round one indivisible unit: a reader
only ever observes the previous complete bundle or the new complete bundle.

Fencing
-------
Every round-protocol message carries ``task_id`` + ``gen`` (training-group
generation). A worker only serves round traffic for the generation installed by
``/prepare``. Generations are *monotonic*: an older prepare can never overwrite
a newer one (it is rejected with 409), so a late prepare from a dead training
group cannot roll a new group backwards. Unknown tasks are rejected with 410.

Crash semantics
---------------
``/commit`` applies one momentum step and atomically persists the new bundle
before acknowledging. A kill at any instant leaves either the previous or the
new complete bundle on disk. After restart the worker reloads that bundle but
stays generation-neutral until the coordinator calls ``/prepare``, which rolls
it to the last *confirmed* round (possibly discarding an unconfirmed commit).
"""

from __future__ import annotations

import asyncio
import glob
import os
import signal
import time
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import lrmath
from storage import atomic_write_json, if_exists_read_json

WORKER_ID = os.environ.get("WORKER_ID", "worker")
DATA_DIR = os.environ.get("WORKER_DATA", "/data")
# Single authoritative bundle file. The legacy paths are only used to migrate
# state written by older builds and to clean up stale leftovers.
TASK_PATH = os.path.join(DATA_DIR, "task.json")
LEGACY_SHARD_PATH = os.path.join(DATA_DIR, "shard.json")
LEGACY_STATE_PATH = os.path.join(DATA_DIR, "state.json")

app = FastAPI(title=f"lr-worker-{WORKER_ID}")

_BUNDLE_KEYS = ("task_id", "gen", "round", "w", "v", "rows")


def validate_bundle(doc: Any) -> Dict[str, Any]:
    """Reject any bundle that is not a complete, self-consistent unit.

    A bundle that fails this check is a half-written / corrupted pairing and
    must never participate in a gradient computation; callers treat the worker
    as holding no usable task until a fresh ``/load`` installs a valid one.
    """
    if not isinstance(doc, dict) or any(k not in doc for k in _BUNDLE_KEYS):
        raise ValueError("task bundle is missing required fields")
    task_id = doc["task_id"]
    rows = doc["rows"]
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task bundle has no task identity")
    if not isinstance(rows, list) or not rows:
        raise ValueError("task bundle holds no shard rows")
    w, v = doc["w"], doc["v"]
    if not (isinstance(w, list) and isinstance(v, list)
            and len(w) == lrmath.N_WEIGHTS and len(v) == lrmath.N_WEIGHTS):
        raise ValueError("task bundle parameters are malformed")
    rnd = int(doc["round"])
    if rnd < 0:
        raise ValueError("task bundle round is negative")
    for i, row in enumerate(rows):
        if (not isinstance(row, dict) or "x" not in row or "y" not in row
                or len(row["x"]) != 2):
            raise ValueError(f"shard row {i} is malformed")
    gen = doc["gen"]
    if gen is not None and not isinstance(gen, int):
        raise ValueError("task bundle generation is malformed")
    return doc


class WorkerState:
    def __init__(self) -> None:
        self.task_id: Optional[str] = None
        self.gen: Optional[int] = None  # active fencing generation
        self.round: int = 0
        self.w: np.ndarray = lrmath.zero_buffers()
        self.v: np.ndarray = lrmath.zero_buffers()
        self.x_aug: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self.rows: list = []
        self.bundle_valid: bool = False
        self.delay_seconds: float = 0.0
        self.started_at: float = time.time()
        self._load_durable()

    # ------------------------------------------------------------------ durable
    def _load_durable(self) -> None:
        os.makedirs(DATA_DIR, exist_ok=True)
        # A crashed atomic write can leave a temp file behind; it never became
        # the bundle, so remove it instead of ever reading it as state.
        for leftover in glob.glob(os.path.join(DATA_DIR, ".tmp-*")):
            try:
                os.unlink(leftover)
            except OSError:
                pass

        doc: Any = None
        try:
            doc = if_exists_read_json(TASK_PATH)
        except (OSError, ValueError) as exc:
            # Unreadable / torn bundle: never use it for gradient work.
            self.bundle_valid = False
            self.bundle_error = f"unreadable task bundle: {exc}"
            doc = None
        if doc is None and os.path.exists(LEGACY_SHARD_PATH):
            # One-time migration from the old two-file layout. The two legacy
            # files are only accepted together; a pairing without both halves
            # is treated as no usable task (the half-written shard/state must
            # not be used for gradient computation).
            try:
                shard = if_exists_read_json(LEGACY_SHARD_PATH)
                state = if_exists_read_json(LEGACY_STATE_PATH)
            except (OSError, ValueError):
                shard, state = None, None
            if isinstance(shard, dict) and isinstance(state, dict) \
                    and shard.get("task_id") == state.get("task_id"):
                doc = {
                    "task_id": shard["task_id"],
                    "gen": None,  # restarted worker must be re-prepared
                    "round": state.get("round", 0),
                    "w": state.get("w"), "v": state.get("v"),
                    "rows": shard.get("rows"),
                }
            try:
                os.unlink(LEGACY_SHARD_PATH)
            except FileNotFoundError:
                pass
            try:
                os.unlink(LEGACY_STATE_PATH)
            except FileNotFoundError:
                pass

        if doc is None:
            return
        try:
            doc = validate_bundle(doc)
        except (ValueError, TypeError) as exc:
            # Corrupt/half-written bundle: stay task-neutral. The file is kept
            # for forensics but is never used; the next /load replaces it.
            self.bundle_valid = False
            self.bundle_error = str(exc)
            return

        self.task_id = doc["task_id"]
        self.gen = doc["gen"]
        self.round = int(doc["round"])
        self.w = np.asarray(doc["w"], dtype=np.float64)
        self.v = np.asarray(doc["v"], dtype=np.float64)
        self.rows = doc["rows"]
        self._install_shard(doc["rows"])
        self.bundle_valid = True

    def _install_shard(self, rows: list) -> None:
        xs = np.asarray([r["x"] for r in rows], dtype=np.float64)
        self.x_aug = lrmath.augment(xs)
        self.y = np.asarray([r["y"] for r in rows], dtype=np.float64)

    def _persist_bundle(self) -> None:
        # One atomic write covers task identity + shard + parameters + round +
        # generation, so the four can never be observed in mixed vintages.
        atomic_write_json(TASK_PATH, {
            "task_id": self.task_id,
            "gen": self.gen,
            "round": int(self.round),
            "w": lrmath.to_list(self.w),
            "v": lrmath.to_list(self.v),
            "rows": self.rows,
            "worker_id": WORKER_ID,
            "saved_at": int(time.time() * 1000),
        })

    # ------------------------------------------------------------------ guards
    def check_ready(self) -> None:
        if not self.bundle_valid or self.task_id is None \
                or self.x_aug is None:
            raise HTTPException(status_code=410,
                                detail="worker holds no valid task bundle")

    def check_fence(self, task_id: str, gen: int) -> None:
        self.check_ready()
        if task_id != self.task_id:
            raise HTTPException(status_code=410,
                                detail="task id mismatch (stale task)")
        if self.gen is None or gen != self.gen:
            raise HTTPException(
                status_code=409,
                detail=f"generation fence: active={self.gen} got={gen}")

    async def inject_delay(self) -> None:
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)

    # ------------------------------------------------------------------ actions
    def load_task(self, task_id: str, worker_id: str, rows: list) -> None:
        if worker_id != WORKER_ID:
            raise HTTPException(status_code=400,
                                detail=f"this worker is {WORKER_ID}")
        # Idempotent re-load of the SAME task: keep every confirmed round and
        # parameter. This is what lets the coordinator finish group building
        # after a crash without asking the user to re-upload the CSV.
        if (self.bundle_valid and self.task_id == task_id
                and self.rows == rows):
            return
        # New task (or a repaired/missing bundle): replace the whole unit in
        # one atomic write, resetting parameters and the confirmed round.
        self.task_id = task_id
        self.rows = rows
        self._install_shard(rows)
        self.round = 0
        self.w = lrmath.zero_buffers()
        self.v = lrmath.zero_buffers()
        self.gen = None
        self.bundle_valid = True
        self._persist_bundle()

    def prepare(self, task_id: str, gen: int, round_: int,
                w: list, v: list) -> Dict[str, Any]:
        self.check_ready()
        if self.task_id != task_id:
            raise HTTPException(status_code=410, detail="task id mismatch")
        if self.gen is not None and int(gen) < int(self.gen):
            # A late prepare from an older training group must never overwrite
            # the newer generation (monotonic generation fence).
            raise HTTPException(
                status_code=409,
                detail=(f"stale prepare: active gen={self.gen} "
                        f"got={gen}; old generations cannot roll back"))
        w_arr = np.asarray(w, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        if w_arr.shape != (lrmath.N_WEIGHTS,) or v_arr.shape != (
                lrmath.N_WEIGHTS,):
            raise HTTPException(status_code=400,
                                detail="prepare buffers have the wrong shape")
        if int(round_) < 0:
            raise HTTPException(status_code=400, detail="negative round")
        # Install the (new or equal) fencing generation.
        self.gen = int(gen)
        # Align (roll back or catch up) to the coordinator's confirmed round.
        changed = (round_ != self.round
                   or not np.array_equal(w_arr, self.w)
                   or not np.array_equal(v_arr, self.v))
        if changed:
            self.round = int(round_)
            self.w = w_arr
            self.v = v_arr
        # Always persist: a new generation must be durable even when the
        # confirmed round and buffers themselves did not change.
        self._persist_bundle()
        return {"worker_id": WORKER_ID, "gen": self.gen,
                "round": self.round, "durable_round": self.round}

    def gradient(self, task_id: str, gen: int,
                 round_: int) -> Dict[str, Any]:
        self.check_fence(task_id, gen)
        if round_ != self.round + 1:
            raise HTTPException(
                status_code=409,
                detail=f"round out of order: at {self.round}, got {round_}")
        # Return per-sample residuals rather than a pre-summed shard gradient:
        # the coordinator rebuilds the full-data average gradient in canonical
        # row order, matching the single-process reference bit-for-bit.
        residuals, shard_loss = lrmath.shard_residuals(
            self.x_aug, self.y, self.w)
        return {
            "worker_id": WORKER_ID, "task_id": task_id, "gen": gen,
            "round": round_, "n": int(self.x_aug.shape[0]),
            "residuals": lrmath.to_list(residuals),
            "shard_loss": shard_loss,
            "from_round": self.round,
        }

    def commit(self, task_id: str, gen: int, round_: int,
               grad: list) -> Dict[str, Any]:
        self.check_fence(task_id, gen)
        # Idempotent at-least-once commit: a retried commit for an already
        # persisted round returns the stored state instead of applying twice.
        if round_ == self.round:
            return {"worker_id": WORKER_ID, "gen": gen, "round": self.round,
                    "w": lrmath.to_list(self.w),
                    "v": lrmath.to_list(self.v), "dedup": True}
        if round_ != self.round + 1:
            raise HTTPException(
                status_code=409,
                detail=f"round out of order: at {self.round}, got {round_}")
        new_w, new_v = lrmath.momentum_update(self.w, self.v, grad)
        # Persist BEFORE acknowledging: the coordinator only confirms a round
        # after both workers have durably stored exactly this round.
        self.round = int(round_)
        self.w = new_w
        self.v = new_v
        self._persist_bundle()
        return {"worker_id": WORKER_ID, "gen": gen, "round": self.round,
                "w": lrmath.to_list(self.w),
                "v": lrmath.to_list(self.v), "dedup": False}


STATE = WorkerState()


# ---------------------------------------------------------------------- schemas
class LoadIn(BaseModel):
    task_id: str
    worker_id: str
    rows: list = Field(..., min_length=1)


class PrepareIn(BaseModel):
    task_id: str
    gen: int
    round: int
    w: list
    v: list


class GradIn(BaseModel):
    task_id: str
    gen: int
    round: int


class CommitIn(BaseModel):
    task_id: str
    gen: int
    round: int
    grad: list


class DelayIn(BaseModel):
    seconds: float = Field(..., ge=0, le=120)


# --------------------------------------------------------------------- routes
@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "worker_id": WORKER_ID, "alive": True,
        "task_id": STATE.task_id, "gen": STATE.gen,
        "round": STATE.round, "durable_round": STATE.round,
        "bundle_valid": STATE.bundle_valid,
        "shard_size": len(STATE.rows),
        "delay_seconds": STATE.delay_seconds,
        "uptime": round(time.time() - STATE.started_at, 3),
        "pid": os.getpid(),
    }


@app.post("/load")
async def load(body: LoadIn) -> Dict[str, Any]:
    STATE.load_task(body.task_id, body.worker_id, body.rows)
    return {"worker_id": WORKER_ID, "task_id": STATE.task_id,
            "n": STATE.x_aug.shape[0], "round": STATE.round,
            "bundle_valid": STATE.bundle_valid}


@app.post("/prepare")
async def prepare(body: PrepareIn) -> Dict[str, Any]:
    await STATE.inject_delay()
    return STATE.prepare(body.task_id, body.gen, body.round, body.w, body.v)


@app.post("/gradient")
async def gradient(body: GradIn) -> Dict[str, Any]:
    await STATE.inject_delay()
    return STATE.gradient(body.task_id, body.gen, body.round)


@app.post("/commit")
async def commit(body: CommitIn) -> Dict[str, Any]:
    await STATE.inject_delay()
    return STATE.commit(body.task_id, body.gen, body.round, body.grad)


@app.post("/delay")
async def set_delay(body: DelayIn) -> Dict[str, Any]:
    STATE.delay_seconds = float(body.seconds)
    return {"worker_id": WORKER_ID, "delay_seconds": STATE.delay_seconds}


@app.post("/kill")
async def kill() -> Dict[str, Any]:
    # Strong kill: SIGKILL on self, no cleanup handlers, like `kill -9`.
    # The container entrypoint supervisor respawns the process; the group
    # itself stays paused because the coordinator fences the fresh process.
    os.kill(os.getpid(), signal.SIGKILL)
    raise RuntimeError("unreachable")  # pragma: no cover
