"""打球音の音色で、打った音とほかの音を分ける（N20）。"""

import numpy as np
import pandas as pd

from smash_speed.drill import drill_hits
from smash_speed.drill_pick import PickOptions
from smash_speed.drill_tone import MIN_EACH, sound_shapes, tone_scores

RATE, FPS, SIZE = 48000, 30.0, (1920, 1080)


def _sound(times, hz, amps, duration_s, seed=0) -> np.ndarray:
    """雑音の上に、時刻・高さ [Hz]・大きさの、すぐ消える音を入れた波形。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.002, int(duration_s * RATE))
    s = np.arange(int(0.03 * RATE)) / RATE
    for t, f, a in zip(times, hz, amps):
        i = int(t * RATE)
        x[i:i + len(s)] += a * np.exp(-s / 0.004) * np.sin(2 * np.pi * f * rng.uniform(0.95, 1.05) * s)
    return x


def test_shapes_ignore_loudness():
    x = _sound([0.5, 1.0, 1.5], [3000, 3000, 800], [0.8, 0.2, 0.5], 2.0)
    a, b, c = sound_shapes(x, RATE, np.array([0.5, 1.0, 1.5]))
    assert np.abs(a - b)[:16].mean() < 0.5 * np.abs(a - c)[:16].mean()
    assert np.isnan(sound_shapes(x, RATE, np.array([0.0, np.nan, 5.0]))).all()     # 波形の端・外と、音のない候補


def test_tone_is_learned_from_the_clear_sounds_of_the_same_video():
    n = 240
    t = 0.5 + 0.4 * np.arange(n)
    hit = np.arange(n) % 2 == 0
    x = _sound(t, np.where(hit, 3000, 800), np.full(n, 0.5), t[-1] + 1)
    s = sound_shapes(x, RATE, t)
    score = np.where(hit, 6.0, -6.0)
    score[:20] = 0.0                      # 点では決められない音
    tone = tone_scores(s, score, hit)
    assert (tone[:20][hit[:20]] > 0).all() and (tone[:20][~hit[:20]] < 0).all()
    s[5] = np.nan
    assert tone_scores(s, score, hit)[5] == 0.0
    # 学ぶ音が足りない・音色が同じなら使わない
    few = np.where(np.cumsum(hit) < MIN_EACH, score, np.minimum(score, 0.0))
    assert tone_scores(s, few, hit) is None
    same = sound_shapes(_sound(t, np.full(n, 3000), np.full(n, 0.5), t[-1] + 1), RATE, t)
    assert tone_scores(same, score, hit) is None


def _scene():
    """打ち合い 6 回。始まる前と終わった後に、打つ間に合った構える音・落ちた音（打球より強く、別の音色）がある。"""
    rng = np.random.default_rng(3)
    gap, starts, n = 0.8, 2.0 + 26.0 * np.arange(6), 20
    hits = np.concatenate([s + gap * np.arange(n) for s in starts])
    near = np.concatenate([[s - gap, s + gap * n] for s in starts])
    noise = np.concatenate([near, *[s + gap * n + np.arange(1.5, 7.0, 0.55) for s in starts]])
    t = np.arange(0.0, starts[-1] + 26.0, 1 / FPS)
    k = np.searchsorted(hits, t, side="right") - 1
    u = (t - hits[np.maximum(k, 0)]) / gap
    ok = (k >= 0) & (u <= np.where(k % n == n - 1, 0.6, 1.0))      # 最後の球は、落ちる前に見えなくなる
    x = np.where(k % 2 == 0, 400 + 1100 * u, 1500 - 1100 * u)
    det = pd.DataFrame({"frame": np.arange(len(t)), "timestamp": t, "x_px": np.where(ok, x + rng.normal(0, 1.5, len(t)), np.nan),
                        "y_px": np.where(ok, 500 - 500 * u * (1 - u), np.nan), "visible": ok.astype(int), "confidence": 0.6})
    onsets = sorted([(float(a), 30.0) for a in hits] + [(float(a), 60.0 if a in near else 6.0) for a in noise])
    wave = _sound(np.r_[hits, noise], np.r_[np.full(len(hits), 3000.0), np.full(len(noise), 800.0)],
                  np.full(len(hits) + len(noise), 0.5), t[-1] + 1)
    return det, hits, onsets, (wave, RATE)


def test_sounds_of_another_tone_are_not_hits():
    det, hits, onsets, sound = _scene()

    def count(s) -> tuple[int, int]:
        found = np.array([h.t for h in drill_hits(det, FPS, onsets, SIZE, sound=s)])
        near = np.abs(found[:, None] - hits[None]).min(1) < 0.1
        return int(near.sum()), int((~near).sum())

    (true0, extra0), (true1, extra1) = count(None), count(sound)
    assert extra0 > 0                      # 音色を見なければ、余分な打球が残る場面
    assert extra1 < extra0 and true1 >= true0


def test_a_track_change_is_not_dropped_for_its_sound(monkeypatch):
    # 音色が悪くても、軌道の変化のある打球は減らない（近くの別の音と組になっただけのことがある）
    import smash_speed.drill_pick as dp

    det, hits, onsets, sound = _scene()
    before = [h.t for h in drill_hits(det, FPS, onsets, SIZE) if h.method != "audio"]
    monkeypatch.setattr(dp, "tone_scores", lambda s, score, picked: np.full(len(score), -PickOptions().tone_cap))
    after = np.array([h.t for h in drill_hits(det, FPS, onsets, SIZE, sound=sound)])
    assert all(np.abs(after - t).min() < 0.01 for t in before)
