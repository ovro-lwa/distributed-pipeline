import pytest

from ovro_fastcal import flagging

ADD, FALL = [29, 37, 41, 42, 56, 92], [1, 2, 3]
FAILED = """2026-12-02 02:27:39,640 - DataPrep - ERROR - MNC bad antenna helper script failed during execution.
2026-12-02 02:27:39,640 - DataPrep - WARNING - MNC identification failed or skipped. Falling back to ADDITIONAL_BAD_ANTENNAS.
2026-12-02 02:27:39,640 - DataPrep - INFO - Applying flags using CASA flagdata.
2026-12-02 02:27:39,640 - DataPrep - INFO - Total antennas being flagged: 6
"""


def test_replay_failed_lookup_gives_additional_list():
    ants, outcome, block = flagging.replay_bad_antennas(FAILED, ADD, FALL)
    assert (ants, outcome) == (sorted(ADD), "additional")
    assert block == ""                                    # no lookup block in this excerpt


def test_replay_empty_lookup_gives_fallback_list():
    log = ("x - DataPrep - INFO - MNC script returned 0 bad antennas. Applying FALLBACK_BAD_ANTENNAS.\n"
           "x - DataPrep - INFO - Total antennas being flagged: 3\n")
    assert flagging.replay_bad_antennas(log, ADD, FALL)[:2] == ([1, 2, 3], "fallback")


def test_replay_refuses_successful_lookup_and_inconsistent_count():
    ok = ("x - DataPrep - INFO - MNC Helper script identified 51 bad antennas.\n"
          "x - DataPrep - INFO - Combining MNC results with ADDITIONAL_BAD_ANTENNAS.\n"
          "x - DataPrep - INFO - Total antennas being flagged: 57\n")
    with pytest.raises(ValueError, match="--bad-antennas"):
        flagging.replay_bad_antennas(ok, ADD, FALL)
    with pytest.raises(ValueError, match="6"):
        flagging.replay_bad_antennas(FAILED.replace("flagged: 6", "flagged: 7"), ADD, FALL)
    with pytest.raises(ValueError):
        flagging.replay_bad_antennas("nothing here", ADD, FALL)


def test_replay_uses_the_last_run_in_the_log():
    ok = ("x - DataPrep - INFO - Combining MNC results with ADDITIONAL_BAD_ANTENNAS.\n"
          "x - DataPrep - INFO - Total antennas being flagged: 57\n")
    assert flagging.replay_bad_antennas(ok + FAILED, ADD, FALL)[1] == "additional"


def test_replay_returns_the_lookup_block_for_the_run_summary():
    log = ("t - DataPrep - INFO - Identifying bad antennas using MNC helper script...\n"
           "t - ERROR - STDERR:\n"
           "ERROR: anthealth.get_badants failed with MJD 61376.1: etcd connection failed\n" + FAILED)
    _, _, block = flagging.replay_bad_antennas(log, ADD, FALL)
    assert block.splitlines()[0].endswith("Identifying bad antennas using MNC helper script...")
    assert "ERROR: anthealth.get_badants failed" in block
    assert "Falling back" not in block and block.endswith("helper script failed during execution.")
