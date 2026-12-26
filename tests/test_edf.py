import pytest
from preprocessing.annotations import parse_summary
from preprocessing.load_edf import MissingChannels, channel_indices


def test_duplicate_channel_and_missing():
    assert channel_indices(["T8-P8-0", "T8-P8-1"], ["T8-P8"]) == [0]
    with pytest.raises(MissingChannels):
        channel_indices(["FP1-F7"], ["T8-P8"])


def test_summary_parsing(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("File Name: a.edf\nNumber of Seizures in File: 2\nSeizure 1 Start Time: 5 seconds\n"
                 "Seizure 1 End Time: 9 seconds\nSeizure 2 Start Time: 20 seconds\n"
                 "Seizure 2 End Time: 30 seconds\n")
    assert parse_summary(f) == {"a.edf": [(5.0, 9.0), (20.0, 30.0)]}
