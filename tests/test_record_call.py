from bench.record_call import FPS, frame_at


def test_the_picture_never_drifts_from_the_clock() -> None:
    """At any frame rate, each tick shows the newest frame that existed by then."""
    for gap in (1 / 47, 1 / 24, 0.3):
        times = [0.05 + i * gap for i in range(round(60 / gap))]
        shown = frame_at(times, 60 * FPS)
        assert shown[0] == 0
        assert all(0 <= n / FPS - times[i] < gap + 1e-6 for n, i in enumerate(shown) if n > 1)
