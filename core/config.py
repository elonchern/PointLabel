import numpy as np
import yaml
import json
import random
import os
from pathlib import Path
from copy import deepcopy
import tempfile



class ParameterConfig:
    ALLOWED_MODEL_TYPES = {"vit_h", "vit_l", "vit_b"}

    # 可选：设备与枚举的白名单（只在提供时校验）
    ALLOWED_DEVICES = {"cuda", "cpu"}
    ALLOWED_LAUNCHERS = {"none", "pytorch"}
    ALLOWED_ATTENTION_TYPES = {"swin"}  # 现在就这一个，后续可加

    # 布尔键：出现就转成 bool
    BOOL_KEYS = {
        "labels_3D_vis", "save_opt_flow", "save_depth", "save_visibility",
        "distributed", "strict_resume", "no_resume_optimizer",
        "dir_paired_data", "save_flo_flow", "pred_bidir_flow",
        "fwd_bwd_consistency_check", "use_dwvf",
    }

    # 目录键：出现时按“目录”校验
    DIR_KEYS = {
        "optical_path", "labels_3D", "label_2D", "depth_fold",
        "scatter_label", "visible"
    }

    # 文件键：出现时按“文件”校验
    FILE_KEYS = {
        "sam_checkpoint", "gmflow_checkpoint", "parameter_config", "label_config", "calib",
        "gdino_config", "gdino_checkpoint", "sam2_checkpoint"
    }

    # 整数键（出现时转 int 并做基本合理性检查）
    INT_KEYS = {
        "seed", "iterations",
        "num_scales", "feature_channels", "upsample_factor",
        "num_transformer_layers", "num_head", "ffn_dim_expansion",
        "padding_factor", "local_rank",
    }

    # int 列表键：出现时确保是 list[int]
    LIST_INT_KEYS = {
        "attn_splits_list", "corr_radius_list", "prop_radius_list",
        "gpu", "gpu_ids",
    }

    # 字符串枚举键：出现时校验枚举
    ENUM_KEYS = {
        "device": {"cuda", "cpu"},
        "launcher": {"none", "pytorch"},
        "attention_type": {"swin"},
        "model_type": {"vit_h", "vit_l", "vit_b"},  # 冗余加入，集中处理更直观
    }

    # 允许为 None / "None" / 空 的键（出现时可为空，不强制存在性）
    NONEABLE_KEYS = {
        "inference_size", "label_2D", "depth_fold",
        
    }

    def __init__(self, yaml_path: str):
        yaml_path = str(Path(yaml_path).expanduser())
        super().__setattr__('yaml_path', yaml_path)
        super().__setattr__('_config', self.load(yaml_path))
        self._normalize_paths()  # 加载后立即展开相对路径，确保内存中始终是绝对路径

    @staticmethod
    def load(yaml_path: str):
        p = Path(yaml_path).expanduser()
        if not p.exists():
            return {}
        try:
            with p.open('r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                return data or {}
        except Exception:
            # 读失败时不抛死，返回空，交给 validate 再决定
            return {}

    # ---- 属性/字典风格访问 ----
    def __getattr__(self, name):
        try:
            return self._config[name]
        except KeyError:
            raise AttributeError(f"No such config key: {name}")

    def __setattr__(self, name, value):
        if name in ('yaml_path', '_config'):
            super().__setattr__(name, value)
        else:
            self._config[name] = value

    def __getitem__(self, key):
        return self._config[key]

    def __setitem__(self, key, value):
        self._config[key] = value

    def get(self, key, default=None):
        return self._config.get(key, default)

    # ---- 实用增强 ----
    def update(self, update_dict: dict, *, deep=False):
        update_dict = update_dict or {}
        if deep:
            self._deep_update(self._config, update_dict)
        else:
            self._config.update(update_dict)

    def as_dict(self):
        return deepcopy(self._config)

    def _deep_update(self, base: dict, other: dict):
        for k, v in other.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                self._deep_update(base[k], v)
            else:
                base[k] = v

    # ---- 统一的清洗与校验 ----
    def _clean_value(self, key, value):
        # 统一清洗：占位、None 字符串等 -> 空；路径展开 ~ 和环境变量
        if value is None:
            return ""
        if isinstance(value, str):
            t = value.strip()
            if t.lower() in {"none", "null", "no path selected", "no file selected", ""}:
                return ""
            t = os.path.expanduser(os.path.expandvars(t))
            return t
        return value

    def _normalize_paths(self):
        # project_root: YAML parent's parent = project root
        project_root = Path(self.yaml_path).resolve().parent.parent
        for k in (self.DIR_KEYS | self.FILE_KEYS):
            if k not in self._config:
                continue
            v = self._clean_value(k, self._config[k])
            if not v:
                self._config[k] = ""
                continue
            try:
                p = Path(v)
                if not p.is_absolute():
                    p = project_root / p
                self._config[k] = str(p.resolve())
            except Exception:
                self._config[k] = v
    def validate(self, *, create_missing_dirs=False):
        cfg = self._config

        # —— 枚举：仅当提供时校验 —— #
        for k, allowed in self.ENUM_KEYS.items():
            if k in cfg and cfg[k] not in (None, ""):
                val = str(cfg[k]).strip()
                if val not in allowed:
                    raise ValueError(f"{k} must be one of {allowed}, got: {cfg[k]}")
                cfg[k] = val  # 归一成字符串

        # —— iterations 范围（强约束） —— #
        it = cfg.get("iterations", 10)
        if isinstance(it, str) and it.isdigit():
            it = int(it)
        if not (isinstance(it, int) and 1 <= it <= 30):
            raise ValueError("iterations must be an int in [1, 30]")
        cfg["iterations"] = it

        # —— 其他整数键：轻校验（给出基本保证即可） —— #
        for k in self.INT_KEYS - {"iterations"}:
            if k not in cfg or cfg[k] in (None, ""):
                continue
            v = cfg[k]
            if isinstance(v, str) and v.lstrip("-").isdigit():
                v = int(v)
            if not isinstance(v, int):
                raise TypeError(f"{k} must be int, got: {type(cfg[k]).__name__}")
            cfg[k] = v

        # —— 布尔键：出现就转 bool —— #
        for k in self.BOOL_KEYS:
            if k in cfg:
                cfg[k] = bool(cfg[k])

        # —— 列表[int] 键 —— #
        for k in self.LIST_INT_KEYS:
            if k not in cfg or cfg[k] in (None, ""):
                continue
            v = cfg[k]
            if isinstance(v, (list, tuple)):
                try:
                    cfg[k] = [int(x) for x in v]
                except Exception:
                    raise TypeError(f"{k} must be a list of ints, got: {v}")
            elif isinstance(v, str):
                # 支持 "1,2,3"
                try:
                    cfg[k] = [int(x.strip()) for x in v.split(",") if x.strip() != ""]
                except Exception:
                    raise TypeError(f"{k} must be a list of ints or comma-separated ints, got: {v}")
            else:
                raise TypeError(f"{k} must be a list of ints, got: {type(v).__name__}")

        # —— 允许 None/空 的键，统一空值 —— #
        for k in self.NONEABLE_KEYS:
            if k in cfg:
                cfg[k] = self._clean_value(k, cfg[k])  # 为空时会被置成 ""

        # —— 路径规范化 —— #
        self._normalize_paths()

        # —— 目录存在性（仅对非空值检查）—— #
        for dk in self.DIR_KEYS:
            v = cfg.get(dk, "")
            if not v:
                continue  # 允许为空
            p = Path(v)
            if not p.exists():
                if create_missing_dirs:
                    p.mkdir(parents=True, exist_ok=True)
                else:
                    raise FileNotFoundError(f"Directory not found: {dk} -> {p}")
            elif not p.is_dir():
                raise NotADirectoryError(f"Expected a directory for {dk}, got file: {p}")

        # —— 文件存在性（仅对非空值检查）—— #
        for fk in self.FILE_KEYS:
            v = cfg.get(fk, "")
            if not v:
                continue  # 允许为空
            p = Path(v)
            if not p.exists():
                raise FileNotFoundError(f"File not found: {fk} -> {p}")
            elif not p.is_file():
                raise IsADirectoryError(f"Expected a file for {fk}, got directory: {p}")

        return True


    # ---- 原子保存 + 备份 ----
    def save(self, save_path: str = None, *, backup=True, create_missing_dirs=False):
        path = Path(save_path or self.yaml_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)

        # 校验（可选择自动创建缺失目录）
        self.validate(create_missing_dirs=create_missing_dirs)

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
        try:
            # relativize abs paths back to project-relative before writing
            project_root = Path(self.yaml_path).resolve().parent.parent
            save_config = deepcopy(self._config)
            for k in (self.DIR_KEYS | self.FILE_KEYS):
                v = save_config.get(k, "")
                if not v:
                    continue
                try:
                    rel = Path(v).relative_to(project_root)
                    save_config[k] = str(rel)
                except ValueError:
                    pass
            with os.fdopen(tmp_fd, 'w', encoding='utf-8') as f:
                yaml.safe_dump(save_config, f, default_flow_style=False, sort_keys=False, allow_unicode=True, indent=2)

            if backup and path.exists():
                bak = path.with_suffix(path.suffix + ".bak")
                try:
                    if bak.exists():
                        bak.unlink()
                    os.replace(str(path), str(bak))
                except Exception:
                    # 备份失败不阻止后续写入
                    pass

            os.replace(tmp_name, str(path))  # 原子替换
        finally:
            # 若出异常，清理临时文件
            try:
                if os.path.exists(tmp_name):
                    os.remove(tmp_name)
            except Exception:
                pass


class LabelConfig:
    def __init__(self, yaml_path):
        self.yaml_path = yaml_path
        self.labels = []
        self._load()

    @staticmethod
    def load_yaml_file(file_name):
        # 如果传入的是相对路径，则基于项目根目录拼接
        if not os.path.isabs(file_name):
            base_dir = os.path.dirname(os.path.dirname(__file__))  # ScatterLabel/ 目录
            file_name = os.path.join(base_dir, file_name)
        with open(file_name, 'r') as f:
            return yaml.safe_load(f)

    def _load(self):
        if not os.path.exists(self.yaml_path):
            self.labels = []
        else:
            config = self.load_yaml_file(self.yaml_path)
            self.labels = config.get("labels", []) if config else []

    def _save(self):
        with open(self.yaml_path, "w") as f:
            yaml.dump({"labels": self.labels}, f, sort_keys=False)

    def _get_next_id(self):
        if not self.labels:
            return 0
        return max(label["id"] for label in self.labels) + 1

    def _random_color(self):
        return [random.randint(0, 255) for _ in range(3)]

    def find_by_name(self, name):
        for label in self.labels:
            if label["name"] == name:
                return label
        return None

    def find_by_color(self, color):
        for label in self.labels:
            if label["color"] == color:
                return label
        return None
    
    def get_color_by_index(self, index):
        if 0 <= index < len(self.labels):
            return self.labels[index]["color"]
        return IndexError  

    def update_label(self, new_labels: dict):
        """
        Update labels using a dictionary of name -> QColor.
        This will replace existing labels, update colors, and remove missing ones.
        """
        updated_names = set()

        for name, qcolor in new_labels.items():
            rgb = [qcolor.red(), qcolor.green(), qcolor.blue()]
            label = self.find_by_name(name)
            if label:
                label["color"] = rgb
            else:
                label = {
                    "id": self._get_next_id(),
                    "name": name,
                    "color": rgb
                }
                self.labels.append(label)
            updated_names.add(name)

        # 删除缺失的标签
        self.labels = [label for label in self.labels if label["name"] in updated_names]
        # 删除 label 后重新连续编号，保证 id 无空洞
        for i, label in enumerate(self.labels):
            label["id"] = i

        # 保存更新
        self._save()

    def get_colormap(self):
        """
        返回按标签ID升序排列的颜色映射，类型为 numpy.ndarray
        :return: np.ndarray, shape=(num_labels, 3)
        """
        sorted_labels = sorted(self.labels, key=lambda x: x["id"])
        return np.array([label["color"] for label in sorted_labels], dtype=np.uint8)
    def get_labels(self):
        return self.labels

    @staticmethod
    def extract_unique_labels(json_path: str, yaml_path: str) -> np.ndarray:
        """
        静态方法：
        根据 yaml_path 中的 label 名称，在 json_path 的 labels 中查找对应的类别 id，
        返回 numpy.ndarray，例如 array([0, 19, 15, ...])
        """
        # 1) 读取 json_path 类别定义
        with open(json_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        labels = cfg.get("labels", [])
        name_to_id = {label["name"]: label["id"] for label in labels}

        # 2) 读取 yaml_path 标注文件
        with open(yaml_path, 'r', encoding='utf-8') as f:
            anno = yaml.safe_load(f)
        if not isinstance(anno, list):
            raise ValueError("yaml_path 内容应为包含若干对象的列表")

        # 3) 收集出现过的类别 id（按出现顺序去重）
        seen = set()
        ordered_ids = []
        for obj in anno:
            if not isinstance(obj, dict) or "label" not in obj:
                continue
            label_name = obj["label"]
            if label_name not in name_to_id:
                raise ValueError(f"在 {json_path} 中找不到 label: {label_name}")
            cid = name_to_id[label_name]
            if cid not in seen:
                seen.add(cid)
                ordered_ids.append(cid)

        return np.array(ordered_ids, dtype=int)
    
    
    
    @staticmethod
    def extract_positions_by_label(scatter_label, label_config, target_label):
        """
        从点标注文件中提取指定类别的正/负样本位置与二分类标签。

        参数
        ----
        scatter_label : str
            点标注文件(YAML/JSON)，形如：
            - {pos: [x,y], label: "car"}
        label_config : str
            类别定义文件(YAML/JSON)，形如：
            labels:
            - {id: 1, name: "car", color: [..]}
            ...
        target_label : int | str
            目标类别。可为类别 id(如 1)或类别名（如 "car"，不区分大小写）。

        返回
        ----
        positive_pos : np.ndarray, shape=(N_pos, 2), dtype=int
        positive_label : np.ndarray, shape=(N_pos,), 值全为 1
        negative_pos : np.ndarray, shape=(N_neg, 2), dtype=int
        negative_label : np.ndarray, shape=(N_neg,), 值全为 0
        """
        # 1) 读取类别定义（兼容 YAML/JSON）
        with open(label_config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        labels_list = cfg.get("labels", [])
        if not isinstance(labels_list, list):
            raise ValueError("label_config 中的 'labels' 应为列表。")

        # 构建映射
        name_to_id = {str(item["name"]).lower(): int(item["id"]) for item in labels_list}
        id_to_name = {int(item["id"]): str(item["name"]) for item in labels_list}

        # 解析 target_label -> target_id
        if isinstance(target_label, (int, np.integer)):
            if target_label not in id_to_name:
                raise ValueError(f"目标类别 id={target_label} 不在类别定义中。")
            target_id = target_label
        elif isinstance(target_label, str):
            key = target_label.lower()
            if key not in name_to_id:
                raise ValueError(f"目标类别名 '{target_label}' 不在类别定义中。")
            target_id = name_to_id[key]
        else:
            raise TypeError("target_label 需为 int(id)或 str(name)。")

        # 2) 读取点标注（兼容 YAML/JSON）
        with open(scatter_label, "r", encoding="utf-8") as f:
            anno = yaml.safe_load(f)
        if not isinstance(anno, list):
            raise ValueError("scatter_label 内容应为包含若干对象的列表。")

        # 3) 遍历并分类
        pos_pos, pos_lab = [], []
        neg_pos, neg_lab = [], []
        for item in anno:
            if not isinstance(item, dict) or "label" not in item or "pos" not in item:
                continue
            lbl_name = str(item["label"]).lower()
            if lbl_name not in name_to_id:
                raise ValueError(f"发现未在类别定义中的 label: {item['label']}")
            cid = name_to_id[lbl_name]
            xy = item["pos"]
            # 保障坐标为长度2的整数
            if not (isinstance(xy, (list, tuple)) and len(xy) == 2):
                raise ValueError(f"pos 格式非法: {xy}")

            if cid == target_id:
                pos_pos.append([int(xy[0]), int(xy[1])])
                pos_lab.append(1)
            else:
                neg_pos.append([int(xy[0]), int(xy[1])])
                neg_lab.append(0)

        # 4) 转为 numpy 数组（空也能返回）
        positive_pos = np.asarray(pos_pos, dtype=int)
        positive_label = np.asarray(pos_lab, dtype=int)
        negative_pos = np.asarray(neg_pos, dtype=int)
        negative_label = np.asarray(neg_lab, dtype=int)

        return positive_pos, positive_label, negative_pos, negative_label


