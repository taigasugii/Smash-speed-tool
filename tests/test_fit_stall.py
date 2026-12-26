"""当てはめの待ち合わせが止まらないことのテスト（ROADMAP の提案「ショットの一覧の当てはめがまれに止まる」）。

子のプロセスが落ちる・子の中で例外が出る・子が計算しないまま返らない・来るはずの仕事が来ない、のどれでも、
待ち続けずに残りをこのプロセスで計算する。テスト自体が止まらないように、どれも別のスレッドで動かして時間を区切る。
"""

import multiprocessing
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from smash_speed import fit_batch, shot_fit
from smash_speed.fit_batch import BatchGate, fit_trajectories, gate_session
from smash_speed.shot_list import _fit_chunks


def _within(seconds: float, fn, *args):
    """``fn(*args)`` を別のスレッドで動かし、``seconds`` 秒で終わらなければ失敗にする（結果を返す）。"""
    box: dict = {}

    def run() -> None:
        try:
            box["out"] = fn(*args)
        except BaseException as e:  # noqa: BLE001
            box["err"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), f"{seconds} 秒で終わらなかった（待ち続けている）"
    if "err" in box:
        raise box["err"]
    return box.get("out")


def _in_child() -> bool:
    return multiprocessing.parent_process() is not None


# 子のプロセスで動かす、ラリーの組の当てはめの代わり（``_fit_groups`` と同じ引数。結果は {ラリー: 組の番号}）
def _groups_ok(fit_args, gids, rally_threads):
    return {g: ("child" if _in_child() else "parent", gids[0]) for g in gids}


def _groups_raise_first(fit_args, gids, rally_threads):
    if _in_child() and gids[0] == 0:
        raise ValueError("子の中の例外")
    return _groups_ok(fit_args, gids, rally_threads)


def _groups_die_first(fit_args, gids, rally_threads):
    if _in_child() and gids[0] == 0:
        os._exit(3)
    time.sleep(0.5)
    return _groups_ok(fit_args, gids, rally_threads)


def _groups_hang_first(fit_args, gids, rally_threads):
    if _in_child() and gids[0] == 0:
        threading.Event().wait()       # 計算しないまま返らない
    return _groups_ok(fit_args, gids, rally_threads)


def _groups_busy(fit_args, gids, rally_threads):
    t0 = time.process_time()
    while time.process_time() - t0 < 2.0:   # 長く計算する（止まってはいない）
        pass
    return _groups_ok(fit_args, gids, rally_threads)


def _sleep_in_child(x):
    if _in_child():
        threading.Event().wait()
    return x * 2


@pytest.fixture
def quick_stall(monkeypatch):
    """止まったとみなすまでの時間を短くする（0.2 秒ごとに見て、3 回続いたら）。

    「計算している」とみなす CPU 時間も、見る間隔と同じ割合で縮める（本番は 5 秒に 0.2 秒＝1 コアの 4%）。
    縮めないと 0.2 秒に 0.2 秒（1 コアをまるごと）を求めることになり、PC が混んでいると起動中・計算中の子も止められる。
    """
    monkeypatch.setattr(shot_fit, "POOL_IDLE_CPU_S", shot_fit.POOL_IDLE_CPU_S * 0.2 / shot_fit.POOL_POLL_S)
    monkeypatch.setattr(shot_fit, "POOL_POLL_S", 0.2)
    monkeypatch.setattr(shot_fit, "POOL_STALL_POLLS", 3)
    monkeypatch.setattr(shot_fit, "POOL_DEAD_POLLS", 2)


def _warm(sec):
    time.sleep(sec)
    return os.getpid()


def _run_chunks(fn, chunks):
    got: dict = {}
    notes: list[str] = []
    with shot_fit.worker_pool(2):
        # 子を 2 つとも起動し終えてから確かめる（混んだ PC では起動の読み込み待ちが、縮めた「止まった」の時間より長い）
        assert len(set(shot_fit.pool_executor().map(_warm, [0.5, 0.5]))) == 2
        _fit_chunks((), chunks, 1, got.update, notes.append, fit_groups=fn)
    return got, notes


CHUNKS = [[0, 2], [1, 3]]


def test_pool_chunks_normal():
    got, notes = _within(120, _run_chunks, _groups_ok, CHUNKS)
    assert got == {0: ("child", 0), 2: ("child", 0), 1: ("child", 1), 3: ("child", 1)}
    assert notes == []


def test_exception_in_child_refits_that_chunk_here():
    """子の中で例外が出た組だけ、このプロセスで計算し直す（前はその例外で一覧全体が終わっていた）。"""
    got, notes = _within(120, _run_chunks, _groups_raise_first, CHUNKS)
    assert got == {0: ("parent", 0), 2: ("parent", 0), 1: ("child", 1), 3: ("child", 1)}
    assert len(notes) == 1 and "ValueError" in notes[0]


def test_child_dying_refits_the_rest_here(quick_stall):
    """子のプロセスが落ちても待ち続けず、返っていない組をこのプロセスで計算する。"""
    got, notes = _within(120, _run_chunks, _groups_die_first, CHUNKS)
    assert set(got) == {0, 1, 2, 3}
    assert got[0] == ("parent", 0)
    assert len(notes) == 1 and "途中で終わりました" in notes[0]


def test_child_hanging_without_computing_is_stopped(quick_stall):
    """子が計算しないまま返らなければ（前は ``as_completed`` で待ち続けた）、子を止めて残りをこのプロセスで計算する。"""
    got, notes = _within(120, _run_chunks, _groups_hang_first, CHUNKS)
    assert got[0] == ("parent", 0) and got[2] == ("parent", 0) and got[1] == ("child", 1)
    assert len(notes) == 1 and "計算しないまま" in notes[0]
    assert not shot_fit._shared_pool


def test_slow_but_computing_child_is_not_stopped(quick_stall):
    """長く計算している子は（止まったとみなすまでの時間より長くても）止めない。"""
    got, notes = _within(120, _run_chunks, _groups_busy, CHUNKS)
    assert all(v[0] == "child" for v in got.values()) and notes == []


def test_parallel_map_with_hanging_child_falls_back(quick_stall):
    """``_parallel_map``（組を使い回すとき）も、子が止まったら 1 つずつ計算し、この先は組を使わない。"""
    def body():
        with shot_fit.worker_pool(2):
            out = shot_fit._parallel_map(_sleep_in_child, [(1,), (2,), (3,)], 2)
            return out, shot_fit.pool_active()

    out, active = _within(120, body)
    assert out == [2, 4, 6] and not active


def test_gate_runs_when_the_expected_task_never_comes(monkeypatch):
    """来るはずの仕事が来ない（スレッドの数え方が実際とずれた）ときも、待っている当てはめは ``GATE_GRACE_S`` 秒で計算する。"""
    monkeypatch.setattr(fit_batch, "_fit_now", lambda jobs: list(jobs))
    monkeypatch.setattr(fit_batch, "GATE_GRACE_S", 0.2)
    gate = BatchGate(n_threads=2, n_tasks=2)    # 2 つ目の仕事は始まらない

    def task():
        gate.enter()
        try:
            return gate.run([("job",)])
        finally:
            gate.leave()

    assert _within(10, task) == [("job",)]
    assert gate.n_forced == 1


def test_gate_does_not_force_while_another_task_is_working(monkeypatch):
    """ほかの仕事がまだ計算の前の処理をしている間は、待ちきれずに計算しない（まとめて解く）。"""
    calls = []
    monkeypatch.setattr(fit_batch, "_fit_now", lambda jobs: calls.append(len(jobs)) or list(jobs))
    monkeypatch.setattr(fit_batch, "GATE_GRACE_S", 0.1)
    out = {}
    with gate_session(2, 2):
        def task(k: int, delay: float) -> None:
            fit_batch._GATE[0].enter()
            try:
                time.sleep(delay)
                out[k] = fit_trajectories([("job", k)])
            finally:
                fit_batch._GATE[0].leave()

        ts = [threading.Thread(target=task, args=(0, 0.0), daemon=True),
              threading.Thread(target=task, args=(1, 0.6), daemon=True)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(10)
        assert not any(t.is_alive() for t in ts)
    assert calls == [2] and out == {0: [("job", 0)], 1: [("job", 1)]}


def test_gate_many_tiny_groups(monkeypatch):
    """短いラリー（当てはめのないもの）がたくさん混じっても、スレッドの順番によらず止まらない。"""
    monkeypatch.setattr(fit_batch, "_fit_now", lambda jobs: list(jobs))
    monkeypatch.setattr(fit_batch, "GATE_GRACE_S", 0.5)
    rng = random.Random(0)

    def trial(n_threads: int, n_tasks: int, quick: set[int]) -> list[int]:
        with gate_session(n_threads, n_tasks) as gate:
            def one(g: int) -> int:
                gate.enter()
                try:
                    if g not in quick:
                        for _ in range(1 + g % 3):
                            fit_trajectories([("j", g)])
                    return g
                finally:
                    gate.leave()

            with ThreadPoolExecutor(n_threads) as ex:
                return list(ex.map(one, range(n_tasks)))

    for _ in range(150):
        nt, nk = rng.randint(2, 8), rng.randint(1, 16)
        quick = {g for g in range(nk) if rng.random() < 0.5}
        assert _within(20, trial, nt, nk, quick) == list(range(nk))
