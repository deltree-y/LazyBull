#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""3.5LCD 组件共享上下文。"""

import json
import os
import random
import signal
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.lazybull.common.config import (  # noqa: F401
    get_config,
    get_data_root,
    get_paper_root,
    get_paper_remote,
    get_respi_local_dir,
    get_shenwan_level,
)
from src.lazybull.common.smb_client import SMBFileReader, parse_smb_url  # noqa: F401
from src.lazybull.common.logger import setup_logger  # noqa: F401
from src.lazybull.portfolio.industry_constraint import load_industry_mapping  # noqa: F401
from scripts.respi.set_backlight import cleanup_backlight_state as _cleanup_backlight_state_helper  # noqa: F401
from scripts.respi.set_backlight import get_pwm_hardware_note as _get_pwm_hardware_note_helper  # noqa: F401
from scripts.respi.set_backlight import set_backlight as _set_backlight_helper  # noqa: F401
from scripts.respi.set_backlight import update_pwm_backlight_state as _update_pwm_backlight_state_helper  # noqa: F401

# ---------- SMB 远端读取器初始化 ----------
_smb_reader = None
_reference_reader = None
_paper_remote_url = get_paper_remote()
if _paper_remote_url:
    try:
        _smb_params = parse_smb_url(_paper_remote_url)
        # 优先从环境变量读取 SMB 凭证，否则使用 guest（可能被 NAS 禁用）
        _smb_user = os.getenv("LAZYBULL_SMB_USER", "")
        _smb_pass = os.getenv("LAZYBULL_SMB_PASS", "")
        _smb_reader = SMBFileReader(
            host=_smb_params["host"],
            share=_smb_params["share"],
            path_prefix=_smb_params["path"],
            username=_smb_user,
            password=_smb_pass,
        )
        if _smb_params["path"]:
            _reference_reader = SMBFileReader(
                host=_smb_params["host"], share=_smb_params["share"],
                path_prefix=_smb_params["path"].rpartition("/")[0],
                username=_smb_user, password=_smb_pass,
            )
        _auth_desc = f"user={_smb_user}" if _smb_user else "guest(未检测到LAZYBULL_SMB_USER)"
        print(
            f"[LCD35] SMB 远端读取器已初始化: "
            f"host={_smb_params['host']}, share={_smb_params['share']}, "
            f"path={_smb_params['path']}, auth={_auth_desc}"
        )
    except Exception as _smb_init_exc:
        print(f"[LCD35] SMB 远端读取器初始化失败: {_smb_init_exc}")
        _smb_reader = None
else:
    print("[LCD35] 未配置 paper_remote，使用本地 paper 数据")


def _read_account_industry(day: str) -> Optional[pd.DataFrame]:
    from scripts.respi.lcd35.industry_reference import read_projection

    if _smb_reader is not None and _reference_reader is None:
        raise ConnectionError("远端账户没有同根申万展示通道")
    return read_projection(Path(get_data_root()), _reference_reader, day.replace("-", ""))


def _read_display_reference(
    relative_path: str, loader_method: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """读取与账户同一数据根的参考表，兼容仅共享账户而在设备保存参考表的部署。"""
    if _reference_reader is not None:
        frame = _reference_reader.read_parquet(relative_path)
        if frame is not None and not frame.empty:
            return frame
    if loader_method is None:
        return None
    from src.lazybull.data import DataLoader, Storage

    loader = DataLoader(storage=Storage(root_path=get_data_root()))
    return getattr(loader, loader_method)()
