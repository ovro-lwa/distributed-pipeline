import os

import numpy as np
import pytest

casacore_tables = pytest.importorskip("casacore.tables")

from ovro_fastcal import flagversions  # noqa: E402


def test_flag_version_in_concat_row_order(tmp_path):
    rows, nchan = 3, 4
    groups = {"18MHz": ["20261202_020908_18MHz.ms", "20261202_020918_18MHz.ms"],
              "23MHz": ["20261202_020908_23MHz.ms", "20261202_020918_23MHz.ms"]}
    prefixes = {}
    for k, sb in enumerate(groups):
        flag = np.zeros((2 * rows, nchan, 4), bool)
        flag[:, :, 0] = np.arange(2 * rows)[:, None] % 2 == k          # distinguishable pattern per subband
        prefixes[sb] = str(tmp_path / sb)
        np.save(prefixes[sb] + ".flag.npy", flag)
        np.save(prefixes[sb] + ".flag_row.npy", np.arange(2 * rows) == k)
    path = flagversions.write_flag_version(str(tmp_path), "applycal_1", groups, prefixes, rows)
    t = casacore_tables.table(path, ack=False)
    got = t.getcol("FLAG")
    # concat order: 0908_18, 0908_23, 0918_18, 0918_23
    expect = np.concatenate([np.load(prefixes["18MHz"] + ".flag.npy")[:rows], np.load(prefixes["23MHz"] + ".flag.npy")[:rows],
                             np.load(prefixes["18MHz"] + ".flag.npy")[rows:], np.load(prefixes["23MHz"] + ".flag.npy")[rows:]])
    np.testing.assert_array_equal(got, expect)
    assert t.getdminfo()["*1"]["TYPE"] == "TiledShapeStMan"
    flagversions.write_version_list(str(tmp_path), [("applycal_1", 0.0)])
    assert open(os.path.join(tmp_path, "FLAG_VERSION_LIST")).read().startswith("applycal_1 : Flags autosave on ")
