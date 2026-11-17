"""End-to-end fault-injection tests against real uvicorn processes.

Spins up one coordinator + two independent worker processes (each with its own
temporary data directory, exactly like the Docker topology) and verifies:

1. clean distributed training equals the single-process reference trajectory
   bit-for-bit;
2. killing a worker mid-training pauses the group, and resume reproduces the
   exact uninterrupted trajectory (no skipped / double-applied round);
3. redoing an unconfirmed round after coordinator restart stays exact;
4. stale-generation messages are fenced (409) and cannot advance a new group;
5. downloaded weights only ever reflect confirmed rounds.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
ROUNDS = 30


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Service:
    def __init__(self, name, module, port, env, health_path="/health"):
        self.name, self.module, self.port, self.env = name, module, port, env
        self.health_path = health_path
        self.proc: subprocess.Popen | None = None

    def start(self):
        import site
        env = dict(os.environ)
        env.update(self.env)
        # Use -P (cwd excluded from sys.path, guarding against planted modules)
        # rather than -I, which would also drop PYTHONPATH and user site
        # packages. The app dir and locally installed deps are supplied here.
        extra = [str(APP), site.getusersitepackages()]
        env["PYTHONPATH"] = os.pathsep.join(extra) + os.pathsep + env.get(
            "PYTHONPATH", "")
        self.proc = subprocess.Popen(
            [sys.executable, "-P", "-m", "uvicorn",
             f"{self.module}:app", "--host", "127.0.0.1",
             "--port", str(self.port)],
            cwd=APP, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self._wait_up()

    def _wait_up(self, timeout=20):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc and self.proc.poll() is not None:
                out = self.proc.stdout.read() if self.proc.stdout else ""
                raise RuntimeError(f"{self.name} exited early:\n{out}")
            try:
                r = httpx.get(
                    f"http://127.0.0.1:{self.port}{self.health_path}",
                    timeout=1.0)
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.15)
        raise TimeoutError(f"{self.name} did not come up")

    def hard_kill(self):
        assert self.proc
        self.proc.send_signal(signal.SIGKILL)
        self.proc.wait()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


@pytest.fixture()
def cluster(tmp_path):
    p1, p2, pc = _free_port(), _free_port(), _free_port()
    d1, d2, dc = (tmp_path / "w1"), (tmp_path / "w2"), (tmp_path / "coord")
    for d in (d1, d2, dc):
        d.mkdir()
    w1 = Service("worker1", "worker", p1,
                 {"WORKER_ID": "worker1", "WORKER_DATA": str(d1)})
    w2 = Service("worker2", "worker", p2,
                 {"WORKER_ID": "worker2", "WORKER_DATA": str(d2)})
    coord = Service("coordinator", "coordinator", pc, {
        "COORD_DATA": str(dc),
        "WORKER1_URL": f"http://127.0.0.1:{p1}",
        "WORKER2_URL": f"http://127.0.0.1:{p2}",
    }, health_path="/api/status")
    w1.start(); w2.start(); coord.start()
    yield {
        "coord": f"http://127.0.0.1:{pc}",
        "coord_svc": coord, "w1": w1, "w2": w2,
        "paths": {"w1": d1, "w2": d2, "coord": dc},
    }
    for s in (w1, w2, coord):
        s.stop()


def _dataset_csv(tmp_path: Path, n: int = 40) -> Path:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(n, 2))
    z = 1.2 * x[:, 0] - 0.6 * x[:, 1]
    y = (1 / (1 + np.exp(-z)) > 0.5).astype(int)
    p = tmp_path / "data.csv"
    lines = ["x1,x2,label"]
    for (a, b), c in zip(x, y):
        lines.append(f"{a:.10f},{b:.10f},{c}")
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def _wait_status(base, predicate, timeout=40):
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        last = httpx.get(base + "/api/status", timeout=5).json()
        if predicate(last):
            return last
        time.sleep(0.25)
    raise AssertionError(f"condition not met; last={json.dumps(last)[:600]}")


def _create_and_start(base, csv_path, rounds=ROUNDS):
    with open(csv_path, "rb") as f:
        r = httpx.post(base + f"/api/job?rounds={rounds}",
                       files={"file": ("data.csv", f, "text/csv")},
                       timeout=15)
    r.raise_for_status()
    httpx.post(base + "/api/start", timeout=10).raise_for_status()


# --------------------------------------------------------------------- tests
def test_clean_run_matches_reference(cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path))
    st = _wait_status(base, lambda d: d["status"] == "completed")
    assert st["confirmed_round"] == ROUNDS

    ref = httpx.get(base + "/api/reference", timeout=10).json()
    # Exact, bit-for-bit equality with uninterrupted single-process training.
    for k, point in enumerate(st["loss_history"]):
        assert point["loss"] == ref["loss"][k]
    assert np.allclose(st["w"], ref["weights"][-1], atol=0.0, rtol=0.0)
    assert np.allclose(st["v"], ref["momentum"][-1], atol=0.0, rtol=0.0)

    # Weights download corresponds to the confirmed round only.
    wdoc = httpx.get(base + "/api/weights", timeout=5).json()
    assert wdoc["confirmed_round"] == ROUNDS
    assert wdoc["weights"]["w1"] == st["w"][1]


def test_worker_kill_and_resume_is_numerically_exact(cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path))
    # Let some rounds confirm, then SIGKILL worker1 mid-flight.
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 8)
    confirmed_at_kill = st["confirmed_round"]
    cluster["w1"].hard_kill()

    st = _wait_status(base, lambda d: d["status"] == "paused")
    assert st["confirmed_round"] == confirmed_at_kill  # nothing half-counted

    # The killed worker's durable bundle never exceeds the confirmed round by
    # more than one (a commit may have landed just before the kill).
    state1 = json.loads((cluster["paths"]["w1"] / "task.json").read_text())
    assert state1["round"] <= confirmed_at_kill + 1
    # The single atomic bundle keeps task id, shard, parameters and round in
    # one self-consistent unit (no half-written pairing can exist).
    assert state1["task_id"] == st["task_id"]
    assert len(state1["rows"]) >= 1
    assert len(state1["w"]) == 3 and len(state1["v"]) == 3

    # Restart the worker process (fresh generation-neutral process).
    cluster["w1"].start()
    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    st = _wait_status(base, lambda d: d["status"] == "completed")

    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(st["loss_history"]):
        assert point["loss"] == ref["loss"][k], f"round {k} differs"
    np.testing.assert_array_equal(np.asarray(st["w"]),
                                  np.asarray(ref["weights"][-1]))
    # Exactly one loss entry per round: no duplicate application.
    rounds_seen = [p["round"] for p in st["loss_history"]]
    assert rounds_seen == list(range(ROUNDS + 1))


def test_coordinator_restart_mid_round_redoes_without_skip(cluster, tmp_path):
    base = cluster["coord"]
    # Add delay so a round is almost certainly in flight at kill time.
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.4}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=12)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 4)
    confirmed = st["confirmed_round"]
    cluster["coord_svc"].hard_kill()
    time.sleep(0.8)  # let at least one delayed in-flight round drift
    cluster["coord_svc"].start()

    st = httpx.get(base + "/api/status", timeout=5).json()
    assert st["status"] == "paused"
    assert st["confirmed_round"] == confirmed
    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    st = _wait_status(base, lambda d: d["status"] == "completed", timeout=60)

    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(st["loss_history"]):
        assert point["loss"] == ref["loss"][k]
    assert [p["round"] for p in st["loss_history"]] == list(range(13))


def test_stale_generation_messages_are_fenced(cluster, tmp_path):
    base = cluster["coord"]
    # Slow each round down so the pause reliably lands while training runs.
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.5}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=10)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 2)
    old_gen = st["gen"]
    task_id = st["task_id"]

    # Pause and resume -> a strictly newer generation is installed.
    deadline = time.time() + 15
    while True:
        r = httpx.post(base + "/api/pause", timeout=5)
        if r.status_code == 200:
            break
        if httpx.get(base + "/api/status").json()["status"] == "completed":
            raise AssertionError("training completed before pause took effect")
        assert time.time() < deadline
        time.sleep(0.3)
    _wait_status(base, lambda d: d["status"] == "paused")
    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    st2 = _wait_status(base, lambda d: d["gen"] > old_gen)
    new_gen = st2["gen"]

    # A late message from the old training group must be rejected (409) and
    # must not mutate any state. Reach the worker directly on its own port.
    w1_port = cluster["w1"].port
    r = httpx.post(f"http://127.0.0.1:{w1_port}/gradient",
                   json={"task_id": task_id, "gen": old_gen,
                         "round": st2["confirmed_round"] + 1},
                   timeout=5)
    assert r.status_code == 409

    # Unknown task id is also rejected.
    r2 = httpx.post(f"http://127.0.0.1:{w1_port}/commit",
                    json={"task_id": "deadbeef", "gen": new_gen,
                          "round": 1, "grad": [0, 0, 0]}, timeout=5)
    assert r2.status_code in (409, 410)

    final = _wait_status(base, lambda d: d["status"] == "completed")
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(final["loss_history"]):
        assert point["loss"] == ref["loss"][k]


def test_full_cluster_reboot_keeps_durable_state(cluster, tmp_path):
    base = cluster["coord"]
    # Slow rounds so the kill reliably lands mid-training, not after completion.
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.4}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=15)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 4)
    confirmed = st["confirmed_round"]
    # Kill every process, then bring the whole cluster back up.
    cluster["coord_svc"].hard_kill()
    cluster["w1"].hard_kill()
    cluster["w2"].hard_kill()
    for s in (cluster["w1"], cluster["w2"], cluster["coord_svc"]):
        s.start()
    st = httpx.get(base + "/api/status", timeout=10).json()
    # More rounds may have confirmed between observation and the kill; the
    # durable invariant that matters is that progress is never lost and the
    # reboot resumes from a confirmed round >= the one we observed.
    assert st["confirmed_round"] >= confirmed
    assert st["status"] in ("paused", "idle", "completed")
    if st["status"] != "completed":
        httpx.post(base + "/api/resume", timeout=15).raise_for_status()
        st = _wait_status(base, lambda d: d["status"] == "completed",
                          timeout=60)
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(st["loss_history"]):
        assert point["loss"] == ref["loss"][k]
    assert [p["round"] for p in st["loss_history"]] == list(range(16))


def test_csv_validation_rules(cluster, tmp_path):
    base = cluster["coord"]
    good = _dataset_csv(tmp_path, n=20)
    # Below the 2-row minimum: header + a single data row -> 400.
    p = tmp_path / "small.csv"
    p.write_text("x1,x2,label\n1,2,0\n")
    with open(p, "rb") as f:
        r = httpx.post(base + "/api/job?rounds=5",
                       files={"file": ("small.csv", f, "text/csv")})
    assert r.status_code == 400
    # The minimum allowed size (2 rows, both classes) is accepted.
    pmin = tmp_path / "min.csv"
    pmin.write_text("1,2,0\n3,4,1\n")  # no header, exactly 2 rows
    with open(pmin, "rb") as f:
        r = httpx.post(base + "/api/job?rounds=3",
                       files={"file": ("min.csv", f, "text/csv")})
    assert r.status_code in (200, 202)
    httpx.post(base + "/api/reset", timeout=5)
    # Bad label.
    p2 = tmp_path / "badlabel.csv"
    lines = good.read_text().splitlines()
    head, body = lines[0], lines[1:]
    body[0] = body[0][:-1] + "9"
    p2.write_text("\n".join([head] + body))
    with open(p2, "rb") as f:
        r = httpx.post(base + "/api/job?rounds=5",
                       files={"file": ("b.csv", f, "text/csv")})
    assert r.status_code == 400
    # Rounds out of range.
    with open(good, "rb") as f:
        r = httpx.post(base + "/api/job?rounds=101",
                       files={"file": ("g.csv", f, "text/csv")})
    assert r.status_code == 400
    # Over the 200-row maximum.
    big = tmp_path / "big.csv"
    rows = ["x1,x2,label"] + [f"{i},1,{i % 2}" for i in range(201)]
    big.write_text("\n".join(rows))
    with open(big, "rb") as f:
        r = httpx.post(base + "/api/job?rounds=5",
                       files={"file": ("big.csv", f, "text/csv")})
    assert r.status_code == 400


def test_download_weights_only_confirmed_and_save_keeps_last(cluster, tmp_path):
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=12)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 5)
    wdoc = httpx.get(base + "/api/weights", timeout=5).json()
    assert wdoc["confirmed_round"] == st["confirmed_round"]
    # On-disk immutable artifact plus latest pointer exist.
    cdir = cluster["paths"]["coord"] / "weights"
    assert (cdir / f"weights_round_{st['confirmed_round']:04d}.json").exists()
    assert (cdir / "weights_latest.json").exists()
    final = _wait_status(base, lambda d: d["status"] == "completed")
    wdoc = httpx.get(base + "/api/weights", timeout=5).json()
    assert wdoc["confirmed_round"] == final["confirmed_round"] == 12


def test_worker_commit_dedup_and_prepare_rollback(cluster, tmp_path):
    """Direct worker protocol: a retried commit applies once, and /prepare
    rolls an unconfirmed advance back to the last confirmed round."""
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=8)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 3)
    task_id, gen = st["task_id"], st["gen"]
    w1_port = cluster["w1"].port
    url = f"http://127.0.0.1:{w1_port}"

    h = httpx.get(url + "/health", timeout=5).json()
    at = h["round"]
    # Gradient for the next round.
    g = httpx.post(url + "/gradient",
                   json={"task_id": task_id, "gen": gen, "round": at + 1},
                   timeout=5).json()
    grad = [0.01, -0.02, 0.03]
    c1 = httpx.post(url + "/commit",
                    json={"task_id": task_id, "gen": gen,
                          "round": at + 1, "grad": grad}, timeout=5).json()
    assert c1["round"] == at + 1 and c1["dedup"] is False
    w_after, v_after = c1["w"], c1["v"]
    # Retried commit for the same round must NOT apply the step a second time.
    c2 = httpx.post(url + "/commit",
                    json={"task_id": task_id, "gen": gen,
                          "round": at + 1, "grad": grad}, timeout=5).json()
    assert c2["dedup"] is True and c2["w"] == w_after and c2["v"] == v_after

    # A newer generation's /prepare rolls the worker back to the confirmed
    # round (discarding the unconfirmed local advance above).
    new_gen = gen + 1
    p = httpx.post(url + "/prepare",
                   json={"task_id": task_id, "gen": new_gen,
                         "round": at, "w": st["w"], "v": st["v"]},
                   timeout=5).json()
    assert p["gen"] == new_gen and p["round"] == at
    h2 = httpx.get(url + "/health", timeout=5).json()
    assert h2["round"] == at and h2["gen"] == new_gen

    # Old-generation traffic is now fenced.
    r = httpx.post(url + "/gradient",
                   json={"task_id": task_id, "gen": gen, "round": at + 1},
                   timeout=5)
    assert r.status_code == 409
    # No skipping rounds: committing round at+2 before at+1 is rejected.
    r2 = httpx.post(url + "/commit",
                    json={"task_id": task_id, "gen": new_gen,
                          "round": at + 2, "grad": grad}, timeout=5)
    assert r2.status_code == 409


def test_delay_endpoint_survives_and_rounds_still_exact(cluster, tmp_path):
    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.2}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=6)
    st = _wait_status(base, lambda d: d["status"] == "completed", timeout=60)
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(st["loss_history"]):
        assert point["loss"] == ref["loss"][k]


# ----------------------------------------------------------------- recovery
def test_group_build_interrupted_finishes_without_csv_reupload(cluster, tmp_path):
    """Fault chain #1: a worker dies while shards are being installed.

    The coordinator must keep the durable upload, expose a retryable state,
    and finish group building from the persisted job alone (no CSV re-send).
    """
    base = cluster["coord"]
    csv_path = _dataset_csv(tmp_path)
    # Kill worker1 before the upload so its /load call fails.
    cluster["w1"].hard_kill()
    with open(csv_path, "rb") as f:
        r = httpx.post(base + "/api/job?rounds=8",
                       files={"file": ("data.csv", f, "text/csv")},
                       timeout=15)
    assert r.status_code == 202
    st = r.json()
    assert st["status"] == "grouping"  # retryable, not a stuck 5xx
    # Coordinator-side durable upload is fully preserved.
    st = httpx.get(base + "/api/status", timeout=5).json()
    assert st["confirmed_round"] == 0 and st["total_rounds"] == 8
    assert st["shard_ready"]["worker2"] is True
    assert st["shard_ready"]["worker1"] is False

    # Bring the worker back and retry group building WITHOUT re-uploading.
    cluster["w1"].start()
    r = httpx.post(base + "/api/retry-load", timeout=15)
    assert r.status_code == 200
    st = _wait_status(base, lambda d: d["both_shards_ready"] is True)
    assert st["status"] == "idle"

    # Training then runs and matches the uninterrupted reference exactly.
    httpx.post(base + "/api/start", timeout=10).raise_for_status()
    st = _wait_status(base, lambda d: d["status"] == "completed")
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(st["loss_history"]):
        assert point["loss"] == ref["loss"][k]
    assert [p["round"] for p in st["loss_history"]] == list(range(9))

    # The restarted worker holds one self-consistent atomic bundle.
    bundle = json.loads(
        (cluster["paths"]["w1"] / "task.json").read_text())
    assert bundle["task_id"] == st["task_id"]
    assert len(bundle["rows"]) == 20  # ceil(40/2)
    assert not list((cluster["paths"]["w1"]).glob(".tmp-*"))


def test_prepare_interrupted_is_retryable_and_old_prepare_fenced(cluster,
                                                                 tmp_path):
    """Fault chain #2: a worker is lost while /prepare is in flight.

    The page must not stay stuck on 'preparing'; resume must re-align both
    sides to the same generation/confirmed round, and the stale prepare
    request must be rejected (409) instead of overwriting the new generation.
    """
    base = cluster["coord"]
    # Slow the round machine so the pause reliably lands at a clean boundary.
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.3}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=30)
    st = _wait_status(base, lambda d: d["confirmed_round"] >= 3)
    confirmed = st["confirmed_round"]
    task_id = st["task_id"]
    # Pause at a clean boundary.
    deadline = time.time() + 15
    while time.time() < deadline:
        r = httpx.post(base + "/api/pause", timeout=5)
        if r.status_code == 200:
            break
        time.sleep(0.3)
    st = _wait_status(base, lambda d: d["status"] == "paused")
    assert st["confirmed_round"] >= confirmed
    confirmed = st["confirmed_round"]
    # Make every prepare slow so the kill lands while prepare is in flight.
    httpx.post(base + "/api/workers/delay", json={"seconds": 1.0}, timeout=5)

    # Resume opens gen G+1 and starts preparing; kill worker1 during prepare.
    r = httpx.post(base + "/api/resume", timeout=15)
    # Either the 202 (prepare failed cleanly) or the process died after ack.
    assert r.status_code in (200, 202)
    cluster["w1"].hard_kill()
    st = _wait_status(base, lambda d: d["status"] in (
        "paused", "running"), timeout=20)
    if st["status"] == "running":
        st = _wait_status(base, lambda d: d["status"] == "paused")
    assert st["confirmed_round"] == confirmed  # no half-counted round
    assert st["status"] == "paused"  # never stuck on 'preparing'
    interrupted_gen = st["gen"]

    # Restart worker1 and recover: a strictly newer generation is installed.
    httpx.post(base + "/api/workers/delay", json={"seconds": 0}, timeout=5)
    cluster["w1"].start()
    r = httpx.post(base + "/api/resume", timeout=20)
    assert r.status_code == 200
    st = _wait_status(base,
                      lambda d: d["gen"] > interrupted_gen
                      and d["status"] == "running")
    new_gen = st["gen"]

    # The stale (older generation) prepare must be refused with 409 and must
    # not mutate the worker's active generation.
    w1_port = cluster["w1"].port
    r = httpx.post(f"http://127.0.0.1:{w1_port}/prepare",
                   json={"task_id": task_id, "gen": interrupted_gen,
                         "round": confirmed,
                         "w": [0.0, 0.0, 0.0], "v": [0.0, 0.0, 0.0]},
                   timeout=5)
    assert r.status_code == 409
    h = httpx.get(f"http://127.0.0.1:{w1_port}/health", timeout=5).json()
    assert h["gen"] == new_gen  # old prepare did not roll the worker back

    final = _wait_status(base, lambda d: d["status"] == "completed")
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(final["loss_history"]):
        assert point["loss"] == ref["loss"][k]
    assert [p["round"] for p in final["loss_history"]] == list(range(31))


def test_worker_rejects_corrupt_bundle_and_recovers_on_reload(cluster, tmp_path):
    """A half-written/corrupt durable bundle must never feed a gradient."""
    base = cluster["coord"]
    httpx.post(base + "/api/workers/delay", json={"seconds": 0.2}, timeout=5)
    _create_and_start(base, _dataset_csv(tmp_path), rounds=20)
    _wait_status(base, lambda d: d["confirmed_round"] >= 3)
    w1_dir = cluster["paths"]["w1"]
    port = cluster["w1"].port

    # Kill the worker (the group pauses), then simulate a torn write of its
    # bundle while the process is dead, and only then restart it.
    cluster["w1"].hard_kill()
    _wait_status(base, lambda d: d["status"] == "paused")
    bundle = w1_dir / "task.json"
    bundle.write_text('{"task_id": "x", "round":', encoding="utf-8")
    cluster["w1"].start()
    h = httpx.get(f"http://127.0.0.1:{port}/health", timeout=5).json()
    assert h["alive"] is True and h["bundle_valid"] is False
    st = httpx.get(base + "/api/status", timeout=5).json()
    assert st["shard_ready"]["worker1"] is False

    # Gradient traffic against the invalid bundle is refused, not computed.
    r = httpx.post(f"http://127.0.0.1:{port}/gradient",
                   json={"task_id": st["task_id"], "gen": 1, "round": 1},
                   timeout=5)
    assert r.status_code == 410

    # Retry group building reinstalls a valid bundle; resume then finishes and
    # still matches the reference trajectory bit-for-bit.
    r = httpx.post(base + "/api/retry-load", timeout=15)
    assert r.status_code == 200
    _wait_status(base, lambda d: d["both_shards_ready"] is True)
    httpx.post(base + "/api/resume", timeout=15).raise_for_status()
    final = _wait_status(base, lambda d: d["status"] == "completed")
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(final["loss_history"]):
        assert point["loss"] == ref["loss"][k]


def test_start_refused_while_grouping_and_worker_holds_previous_round(cluster,
                                                                      tmp_path):
    """New shard must never be paired with an old task's parameters.

    Kill worker1, upload a brand-new task (after reset): worker1 still holds
    the previous task's bundle on disk. Training is blocked until the retry
    installs the new task, and the worker must answer /load for the new task
    with round reset to zero (old parameters discarded atomically).
    """
    base = cluster["coord"]
    _create_and_start(base, _dataset_csv(tmp_path), rounds=5)
    _wait_status(base, lambda d: d["status"] == "completed")
    old_bundle = json.loads(
        (cluster["paths"]["w1"] / "task.json").read_text())
    assert old_bundle["round"] == 5

    cluster["w1"].hard_kill()
    httpx.post(base + "/api/reset", timeout=5).raise_for_status()
    with open(_dataset_csv(tmp_path, n=30), "rb") as f:
        r = httpx.post(base + "/api/job?rounds=4",
                       files={"file": ("data2.csv", f, "text/csv")},
                       timeout=15)
    assert r.status_code == 202 and r.json()["status"] == "grouping"
    # Starting before both shards exist is a 409.
    r = httpx.post(base + "/api/start", timeout=5)
    assert r.status_code == 409

    cluster["w1"].start()
    httpx.post(base + "/api/retry-load", timeout=15).raise_for_status()
    st = _wait_status(base, lambda d: d["both_shards_ready"] is True)
    new_bundle = json.loads(
        (cluster["paths"]["w1"] / "task.json").read_text())
    # Identity changed and old params/round were discarded as one atomic unit.
    assert new_bundle["task_id"] != old_bundle["task_id"]
    assert new_bundle["task_id"] == st["task_id"]
    assert new_bundle["round"] == 0 and new_bundle["gen"] is None
    assert new_bundle["w"] == [0.0, 0.0, 0.0]

    httpx.post(base + "/api/start", timeout=10).raise_for_status()
    final = _wait_status(base, lambda d: d["status"] == "completed")
    ref = httpx.get(base + "/api/reference", timeout=10).json()
    for k, point in enumerate(final["loss_history"]):
        assert point["loss"] == ref["loss"][k]
