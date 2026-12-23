from hush import HOP, N_BINS, SAMPLE_RATE, WIN
from hush.cli import main


def test_frame_geometry():
    assert WIN == 2 * HOP
    assert N_BINS == WIN // 2 + 1
    assert SAMPLE_RATE * HOP // 1000 // 10 == HOP  # 10 ms hop


def test_cli_info(capsys):
    assert main(["info"]) == 0
    assert "hop=480" in capsys.readouterr().out
