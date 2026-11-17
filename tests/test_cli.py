import json

import numpy as np
from affine import Affine

from conftest import LAT0, LON0, write_geotiff
from pix2geo.cli import main


def test_cli_gives_the_status(tmp_path, capsys):
    h = np.full((200, 200), 500.0, np.float32)
    dem = write_geotiff(
        tmp_path / "dem.tif", h, Affine(1 / 3600, 0, LON0 - 1 / 36, 0, -1 / 3600, LAT0 + 1 / 36)
    )
    args = [
        *("--dem", str(dem), "--lat", str(LAT0), "--lon", str(LON0), "--alt", "900"),
        *("--yaw", "0", "--pitch", "0", "--size", "640", "480", "--hfov", "60"),
        *("--pixel", "320", "479", "--pixel", "320", "0", "--backend", "python"),
    ]
    assert main([*args, "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [(r["hit"], r["status"]) for r in rows] == [(True, "hit"), (False, "sky")]
    assert rows[1]["lat"] is None

    assert main(args) == 0
    assert capsys.readouterr().out.splitlines()[-1].split()[-1] == "sky"
