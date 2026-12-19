"""独立 A2.0 账户用合成日截面经 Bot 交易入口生成指令及成交。"""

import json
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from scripts import bot_service
from src.lazybull.common import config as project_config
from src.lazybull.v2.common.model_registry import ModelRegistry, write_model_manifest
from src.lazybull.v2.common.model_schema import VALUE_FEATURE_CANDIDATES
from src.lazybull.v2.core.accounting.engine_state import loads_blob
from src.lazybull.v2.hosts.paper import daily_assembly, entrypoints, factory
from src.lazybull.v2.hosts.paper.config_adapter import (
    PaperHostError,
    prepare_a20_config,
    resolve_engine,
)
from src.lazybull.v2.hosts.paper.state_store import PaperStateStore
from tests.test_v2_a20_model import Member
from tests.test_v2_p4_t2_factory import (
    _CALENDAR_STRS,
    _CODES,
    _flat_config,
    _register_mock_model,
    _write_storage,
)


class FakeModel(factory.MLSignal):
    def __init__(self):
        self.top_n = 20

    feature_columns = ["ret_1"]
    input_columns = ["ret_1", "age_days"]
    model_asof = "20260630"
    model_version = 7
    model_sha256 = "b" * 64

    @staticmethod
    def rank(day, inputs):
        table = inputs.sort_values("ret_1", ascending=False)
        return table.dropna(subset=["ret_1"]).assign(score=lambda df: df.ret_1)


@pytest.fixture
def account(tmp_path, monkeypatch):
    data = tmp_path / "shared_data"
    _write_storage(data)
    root = tmp_path / "paper" / "separate"
    root.mkdir(parents=True)
    config = {
        "extra": {
            "engine": "v2",
            "value_sleeve_version": "A2.0",
            "a20_model_asof": FakeModel.model_asof,
        },
        "paper_trade": {"initial_capital": 1_000_000},
    }
    (root / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(factory.MLSignal, "from_published", lambda path, **kw: FakeModel())
    monkeypatch.setattr(daily_assembly, "require_market_close", lambda day, now: None)
    monkeypatch.setattr(entrypoints, "ensure_value_day", lambda root, day: None)
    monkeypatch.setattr(factory, "get_data_root", lambda: str(data))
    monkeypatch.setattr("src.lazybull.v2.hosts.paper.state_store.get_paper_root", lambda: str(root))
    monkeypatch.setattr(
        factory,
        "_resolve_data_faces",
        lambda _data, _storage, _loader, verbose: _data_faces(data, verbose),
    )

    def inputs(path, day, columns):
        assert path.root == data and columns == FakeModel.input_columns
        return pd.DataFrame(
            {
                "trade_date": day,
                "ts_code": _CODES,
                "ret_1": range(1, len(_CODES) + 1),
                "age_days": 1,
            }
        )

    monkeypatch.setattr(factory.PanelDataStore, "load_value_inputs", inputs)
    return root, data


def _data_faces(data, verbose):
    from src.lazybull.data import DataLoader, Storage

    store = Storage(root_path=str(data))
    return store, DataLoader(storage=store, verbose=verbose)


@pytest.mark.parametrize("old_engine", ["legacy", "v2"])
def test_dingtalk_model_resolves_actual_account_after_publication(tmp_path, monkeypatch, old_engine):
    data = tmp_path / "market"
    _write_storage(data)
    settings = {"data.root": str(data)}
    monkeypatch.setattr(project_config, "get_config", lambda: settings)
    monkeypatch.delenv("LAZYBULL_PAPER_ROOT", raising=False)
    old_account = data / "paper"
    old_account.mkdir()
    _register_mock_model(data / "models/stock_selection", train_end_date="20241231")
    old_config = _flat_config(engine=old_engine)
    (old_account / "config.yaml").write_text(yaml.safe_dump(old_config), encoding="utf8")
    source = tmp_path / "deploy" / "registry"
    version = ModelRegistry(str(source)).register_model(
        model=SimpleNamespace(models=[Member(seed) for seed in (42, 61, 82)]),
        model_type="ensemble",
        train_start_date="20200102",
        train_end_date="20261031",
        feature_columns=list(VALUE_FEATURE_CANDIDATES),
        label_column="neu_y_ret_20",
        n_samples=100,
        train_params={"shared_input": {"clock": "maintenance", "asof": "20261031"}},
    )
    manifest = write_model_manifest(source, version, "20261031")
    weights = f"v{version}_model.joblib"
    digest = json.loads(manifest.read_text(encoding="utf8"))["files"][weights]
    with pytest.raises(ValueError, match="其他账户"):
        entrypoints.publish_value_model(source, data)
    archived = data / "backup"
    old_account.rename(archived)
    old_account = archived
    previous = manifest.rename(source / "a20_model.json")
    assert write_model_manifest(source, version, "20261031") == previous
    manifest.write_bytes(previous.read_bytes())
    with pytest.raises(ValueError, match="两份发布收据"):
        entrypoints.publish_value_model(source, data)
    manifest.unlink()
    target, selected_config = entrypoints.publish_value_model(source, data)
    assert selected_config == data / "paper/config.yaml"
    assert target == data / "models/stock_selection/value/20261031"
    assert (target / "value_model.json").is_file()
    monkeypatch.setattr("src.lazybull.PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(source)
    replies, failures = [], []
    handler = bot_service.SimpleHandler()
    monkeypatch.setattr(
        handler, "_safe_reply_markdown", lambda title, text, incoming: replies.append(text)
    )
    monkeypatch.setattr(handler, "_safe_reply", lambda text, incoming: failures.append(text))
    callback = SimpleNamespace(data={"msgtype": "text", "text": {"content": "model"}})

    monkeypatch.setenv("LAZYBULL_PAPER_ROOT", str(old_account))
    handler.process(callback)
    assert all(s in replies[-1] for s in (str(old_account), old_engine, "20241231"))
    monkeypatch.delenv("LAZYBULL_PAPER_ROOT")
    handler.process(callback)
    assert len(replies) == 2 and not failures
    assert all(
        s in replies[-1] for s in (str(selected_config.parent), "v2", "价值袖", "20261031", digest)
    )
    (target / weights).write_bytes(b"damaged")
    handler.process(callback)
    assert len(replies) == 2 and len(failures) == 1
    assert str(selected_config.parent) in failures[0] and "摘要" in failures[0]


def test_bot_uses_a20_and_executes_next_day(account):
    root, _ = account
    first, second = _CALENDAR_STRS[:2]
    assert entrypoints.resolve_entry_engine() == "v2"
    text = entrypoints.format_v2_model_info()
    assert "价值袖" in text and FakeModel.model_asof in text and FakeModel.model_sha256 in text
    receipt, corrected = bot_service.execute_trade(first)
    assert corrected == first and first in receipt
    store = PaperStateStore(root_path=str(root))
    marker = store.load_run_record("t1", first)
    assert marker["value_sleeve_version"] == "A2.0"
    assert marker["model_version"] == 7 and marker["instructions_count"] > 0
    assert store.load_account()["cash"] == 1_000_000
    first_nav = pd.read_parquet(root / "nav" / "nav.parquet")
    assert len(first_nav) == 1 and first_nav["nav"].iloc[0] == 1.0
    generation = loads_blob(store.load_engine_state_blob())["paper_generation"]
    assert generation["a20_board"][0][0] == _CODES[-1]
    assert generation["sleeve"]["a20_model_sha256"] == FakeModel.model_sha256
    bot_service.execute_trade(second)
    filled = store.load_run_record("t1", second)
    assert filled["fills_count"] > 0
    before = store.load_engine_state_blob()
    positions = loads_blob(before)["fields"]["positions"]
    assert filled["mark_prices"] == {code: pos["last_known_price"] for code, pos in positions.items()}
    (root / "runs" / f"t1_{second}.json").unlink()
    assert (
        bot_service.execute_trade(second)[1] == second and store.load_engine_state_blob() == before
    )
    recovered = store.load_run_record("t1", second)
    assert recovered["mark_prices"] == filled["mark_prices"]
    assert recovered["nav"] == filled["nav"]


def test_account_continuity_keeps_previous_model_board(account, monkeypatch):
    root, data = account
    first, second, third = _CALENDAR_STRS[:3]
    bot_service.execute_trade(first)
    store = PaperStateStore(root_path=str(root))
    original = store.load_engine_state_blob()
    with pytest.raises(PaperHostError, match="下一交易日"):
        bot_service.execute_trade(third)
    assert store.load_engine_state_blob() == original
    model = FakeModel()
    model.model_sha256 = "c" * 64
    model.model_version = 8
    model.model_asof = first
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    config["extra"]["a20_model_asof"] = first
    (root / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(factory.MLSignal, "from_published", lambda path, **kw: model)
    host = factory.create_paper_host(store=store, data_root=str(data))
    previous = host._previous_board(second)[first]
    assert list(previous.ts_code) == [
        s for s, _ in loads_blob(original)["paper_generation"]["a20_board"]
    ]
    host.run_t1(second)
    assert store.load_run_record("t1", first)["a20_model_sha256"] == FakeModel.model_sha256
    assert store.load_run_record("t1", second)["a20_model_sha256"] == model.model_sha256


def test_a20_missing_input_then_valid_no_board(account, monkeypatch):
    root, _ = account
    day = _CALENDAR_STRS[0]
    store = PaperStateStore(root_path=str(root))

    def absent(*args):
        raise FileNotFoundError("结构化分区尚未到达")

    monkeypatch.setattr(factory.PanelDataStore, "load_value_inputs", absent)
    with pytest.raises(PaperHostError, match="结构化分区尚未到达"):
        bot_service.execute_trade(day)
    assert store.load_engine_state_blob() is None
    assert (root / "runs" / f"gap_{day}.json").is_file()
    monkeypatch.setattr(
        factory.PanelDataStore,
        "load_value_inputs",
        lambda *args: pd.DataFrame(columns=["trade_date", "ts_code", "ret_1", "age_days"]),
    )
    message, _ = bot_service.execute_trade(day)
    assert store.load_account()["cash"] == 1_000_000
    assert not store.load_account()["positions"]
    report = json.loads((root / "runs" / f"readiness_{day}.json").read_text(encoding="utf-8"))
    assert report["ok"] and "无合资格股票" in report["derived_family_note"]
    assert report["derived_family_note"] in message


def test_a20_empty_model_column_keeps_daily_nav_and_reports_quality(account, monkeypatch):
    root, _ = account
    day = _CALENDAR_STRS[0]
    original = factory.PanelDataStore.load_value_inputs
    monkeypatch.setattr(
        factory.PanelDataStore, "load_value_inputs",
        lambda *args: original(*args).assign(ret_1=float("nan")),
    )
    text, _ = bot_service.execute_trade(day)
    proof = root / "runs" / f"readiness_{day}.json"
    report = json.loads(proof.read_bytes())
    assert report["ok"] and report["row_count"] == len(_CODES)
    note = report["derived_family_note"]
    assert f"合格 {len(_CODES)}，入榜 0" in note and "全空特征：ret_1" in note and note in text
    nav = pd.read_parquet(root / "nav/nav.parquet")
    assert nav.total_value.tolist() == [1_000_000]
    assert not list((root / "instructions").glob("*.parquet"))
    # 旧版证据只有人数、榜单数及各列缺失率，幂等查询仍能还原原因。
    report["derived_family_note"] = note.split("，模型质量门")[0]
    proof.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    assert note in bot_service.execute_trade(day)[0]
    assert json.loads(proof.read_bytes()) == report


@pytest.mark.parametrize("missing", [True, False])
def test_a20_missing_column_or_unexplained_empty_board_blocks_day(account, monkeypatch, missing):
    root, _ = account
    day = _CALENDAR_STRS[0]
    original = factory.PanelDataStore.load_value_inputs

    if missing:
        monkeypatch.setattr(
            factory.PanelDataStore, "load_value_inputs",
            lambda *args: original(*args).drop(columns="age_days"),
        )
        reason = "缺少评分输入列.*age_days"
    else:
        monkeypatch.setattr(
            FakeModel, "rank", staticmethod(lambda day, inputs: inputs.iloc[:0].assign(score=0.0))
        )
        reason = "评分数量异常"
    with pytest.raises(PaperHostError, match=reason):
        bot_service.execute_trade(day)
    store = PaperStateStore(root_path=str(root))
    assert store.load_engine_state_blob() is None
    assert store.load_run_record("t1", day) is None
    assert not (root / "nav/nav.parquet").exists()
    assert not list((root / "instructions").glob("*.parquet"))


@pytest.mark.parametrize(
    "key,value", [("model_version", 24022), ("position_sizing", "kelly"), ("max_per_industry", 5)]
)
def test_reject_old_account_config(key, value):
    with pytest.raises(PaperHostError, match=key):
        prepare_a20_config({"a20_model_asof": "20261031", key: value})


def test_reject_misrouted_sleeve():
    with pytest.raises(PaperHostError, match="engine=v2"):
        resolve_engine({"value_sleeve_version": "A2.0"})
    with pytest.raises(PaperHostError, match="未知"):
        resolve_engine({"value_sleeve_version": "A2.1"})


def test_same_day_requires_shanghai_close():
    close = pd.Timestamp("2026-12-09T07:00:00Z")
    with pytest.raises(ValueError, match="15:00"):
        daily_assembly.require_market_close("20261209", close - pd.Timedelta(seconds=1))
    daily_assembly.require_market_close("20261209", close)


def test_corrupt_source_aborts_without_new_generation(account, monkeypatch):
    root, _ = account
    day = _CALENDAR_STRS[0]

    def corrupt(*args):
        raise ValueError("截面证券重复")

    monkeypatch.setattr(factory.PanelDataStore, "load_value_inputs", corrupt)
    with pytest.raises(PaperHostError, match="截面证券重复"):
        bot_service.execute_trade(day)
    assert PaperStateStore(root_path=str(root)).load_engine_state_blob() is None


def test_daily_nav_without_fills_and_recovery(account, monkeypatch):
    root, _ = account
    first, second = _CALENDAR_STRS[:2]
    empty = pd.DataFrame(columns=["trade_date", "ts_code", "ret_1", "age_days"])
    monkeypatch.setattr(factory.PanelDataStore, "load_value_inputs", lambda *args: empty)
    bot_service.execute_trade(first)
    nav_path = root / "nav/nav.parquet"
    nav_path.unlink()
    bot_service.execute_trade(first)
    bot_service.execute_trade(second)
    bot_service.execute_trade(second)
    nav = pd.read_parquet(nav_path)
    assert nav.trade_date.tolist() == [first, second]
    assert nav.total_value.tolist() == [1_000_000, 1_000_000]
    assert nav.nav.tolist() == [1.0, 1.0]
