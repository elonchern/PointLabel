# scatterlabel/app.py
# -*- coding: utf-8 -*-
import os
import sys
from PyQt5.QtWidgets import QApplication
from .core.config import ParameterConfig, LabelConfig
from .main_window import ScatterLabel

def _resolve_path(p: str) -> str:
    """把相对路径转成基于包目录的绝对路径，避免 cwd 影响。"""
    if os.path.isabs(p):
        return p
    base = os.path.dirname(__file__)  # 指向 scatterlabel/ 目录
    return os.path.normpath(os.path.join(base, p))

def parse_config(parameter_config: str, label_config: str) -> ParameterConfig:
    parameter_config = _resolve_path(parameter_config)
    label_config = _resolve_path(label_config)

    cfg = ParameterConfig(parameter_config)
    # 把路径记录到 config（关键！）
    cfg.parameter_config = parameter_config
    cfg.label_config = label_config

    # 如需在运行期读取标签内容，放到一个独立 key，避免污染顶层
    cfg.labels_runtime = LabelConfig.load_yaml_file(label_config) or {}

    return cfg

def main(parameter_config: str, label_config: str):
    config = parse_config(parameter_config, label_config)
    app = QApplication(sys.argv)
    win = ScatterLabel(config)
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    # 使用 _resolve_path 确保从任意 cwd 启动都能找到配置文件
    parameter_yaml = _resolve_path("config/path_config.yaml")
    label_yaml = _resolve_path("config/scatter_label.yaml")
    main(parameter_yaml, label_yaml)
    
