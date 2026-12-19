"""发布日投影的本地、模拟 SMB 与纸面展示一致性。"""

import json

import pandas as pd
import pytest

from scripts.respi.lcd35.industry_reference import names_by_level, read_projection
from src.lazybull.data.sw_store import READY
from src.lazybull.data.sw_views import resolve_view
from src.lazybull.v2.hosts.paper.entrypoints import _load_industries
from test_v2_e4b_sw_source import Client, make_root
from test_v2_e4b_sw_store import update


class SMB:
    def __init__(self, root):
        self.root = root
        self.disconnected = False

    def _read_file(self, path):
        if self.disconnected:
            raise ConnectionError("SMB 模拟断连")
        return (self.root / path).read_bytes()

    def read_json(self, path):
        return json.loads(self._read_file(path))


def publish(root, day, clock):
    record = update(root, Client(), day, clock)
    path = root / READY / f"{day}.json"
    path.write_text(json.dumps({"day": day, "industry": record}), encoding="utf-8")


def test_local_remote_and_paper_agree(tmp_path, monkeypatch):
    make_root(tmp_path)
    publish(tmp_path, "20261218", "2026-12-18T15:00:00.000001+08:00")
    publish(tmp_path, "20261221", "2026-12-21T16:00:00+08:00")
    remote = SMB(tmp_path)
    monkeypatch.setattr("src.lazybull.v2.hosts.paper.entrypoints.get_shenwan_level", lambda: "l3")
    for day, expected in (("20261221", "电子配件"), ("20261218", "电子器件")):
        local = names_by_level(read_projection(tmp_path, None, day))
        smb = names_by_level(read_projection(tmp_path, remote, day))
        paper, _ = _load_industries(tmp_path, day)
        assert local == smb
        assert paper["300480.SZ"] == local["300480.SZ"][2] == expected
        assert "600000.SH" in local
        assert "920097.BJ" not in local
        index = pd.Index(["300480.SZ"], name="ts_code")
        assert resolve_view(tmp_path, day).groups(index).l3_name.iloc[0] == expected
    with pytest.raises(FileNotFoundError, match="20261222"):
        read_projection(tmp_path, remote, "20261222")
    remote.disconnected = True
    with pytest.raises(ConnectionError):
        read_projection(tmp_path, remote, "20261221")


def test_legacy_root_does_not_require_projection(tmp_path):
    assert read_projection(tmp_path, None, "20261221") is None
    assert read_projection(tmp_path, SMB(tmp_path), "20261221") is None
