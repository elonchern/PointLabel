# services/annotation_index.py
import sqlite3
import time
import json
import re
from pathlib import Path

class DatasetIndex:
    """
    负责把图像路径(绝对)映射到：
      - 标注 JSON (annotations)
      - 2D 分割图像 (seg2d)
      - 3D 伪标签 .npy (seg3d)
      - 3D 可视化 .ply (ply3d)

    统一约定：
      - 数据库文件: <dataset_root>/annotations.db
      - labels_root: JSON 统一保存目录（例如 config.scatter_label）
      - 记录中均包含: seq, cam_idx, stem，便于“同一帧多相机”的聚合查询
      - resolve* 系列：严格只读，不创建库/表；库或表缺失时抛 FileNotFoundError
      - upsert* 系列：自动创建/迁移表结构（老库补列），写入幂等（REPLACE）
      - 默认命名: <seq>_cam<idx>_<stem>.<ext>
    """

    # ---------- 初始化 ----------
    def __init__(self, dataset_root_name: str, labels_root: str):
        self.dataset_root_name = dataset_root_name
        self.labels_root = Path(labels_root).resolve() if labels_root else None

    # ---------- 基础内部工具 ----------
    def _find_dataset_root(self, image_path: Path) -> Path:
        p = image_path.resolve()
        for parent in [p] + list(p.parents):
            if parent.name == self.dataset_root_name:
                return parent
        raise ValueError(f"未找到数据集根目录 {self.dataset_root_name}（起点: {p}）")

    def _db_path_for(self, image_path: Path) -> Path:
        root = self._find_dataset_root(image_path)
        return root / "annotations.db"

    @staticmethod
    def _rel_to_root(abs_path: Path, root: Path) -> str:
        return str(abs_path.resolve().relative_to(root))

    @staticmethod
    def _split_seq_cam(image_path: Path):
        """返回 (seq, cam_idx)。例：.../04/image_2/000000.png -> ('04','2')"""
        p = image_path.resolve()
        parts = p.parts
        seq, cam_idx = None, None
        for i, part in enumerate(parts):
            m = re.fullmatch(r"image_(\d+)", part)
            if m:
                cam_idx = m.group(1)
                seq = parts[i - 1] if i > 0 else None
                break
        return seq, cam_idx

    # 只读连接（库不存在不会创建）
    @staticmethod
    def _connect_rw(db_path: Path):
        return sqlite3.connect(f"file:{db_path}?mode=rw", uri=True)

    # 可创建连接（写侧可创建/迁移）
    @staticmethod
    def _connect_create(db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(str(db_path))

    # ---------- 表结构确保/迁移 ----------
    @staticmethod
    def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
        cur = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? LIMIT 1", (name,)
        )
        return cur.fetchone() is not None

    @staticmethod
    def _columns(conn: sqlite3.Connection, name: str):
        return {row[1] for row in conn.execute(f"PRAGMA table_info({name})")}

    def _ensure_annotations_table(self, conn: sqlite3.Connection):
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS annotations (
                image_rel  TEXT PRIMARY KEY,
                json_rel   TEXT NOT NULL,
                updated_at INTEGER
            );
            """
        )
        cols = self._columns(conn, "annotations")
        for col in ("seq", "cam_idx", "stem"):
            if col not in cols:
                conn.execute(f"ALTER TABLE annotations ADD COLUMN {col} TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_annotations_seq_stem ON annotations(seq, stem);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_json_rel ON annotations(json_rel);")
        conn.commit()

    def _ensure_seg2d_table(self, conn: sqlite3.Connection):
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS seg2d (
                image_rel  TEXT PRIMARY KEY,
                seg_rel    TEXT NOT NULL,
                updated_at INTEGER
            );
            """
        )
        cols = self._columns(conn, "seg2d")
        for col in ("seq", "cam_idx", "stem"):
            if col not in cols:
                conn.execute(f"ALTER TABLE seg2d ADD COLUMN {col} TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS seg2d_seq_stem ON seg2d(seq, stem);")
        conn.commit()

    def _ensure_seg3d_table(self, conn: sqlite3.Connection):
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS seg3d (
                image_rel   TEXT PRIMARY KEY,
                pseudo_rel  TEXT NOT NULL,
                updated_at  INTEGER
            );
            """
        )
        cols = self._columns(conn, "seg3d")
        for col in ("seq", "cam_idx", "stem"):
            if col not in cols:
                conn.execute(f"ALTER TABLE seg3d ADD COLUMN {col} TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS seg3d_seq_stem ON seg3d(seq, stem);")
        conn.commit()

    def _ensure_ply3d_table(self, conn: sqlite3.Connection):
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ply3d (
                image_rel  TEXT PRIMARY KEY,
                ply_rel    TEXT NOT NULL,
                updated_at INTEGER
            );
            """
        )
        cols = self._columns(conn, "ply3d")
        for col in ("seq", "cam_idx", "stem"):
            if col not in cols:
                conn.execute(f"ALTER TABLE ply3d ADD COLUMN {col} TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS ply3d_seq_stem ON ply3d(seq, stem);")
        conn.commit()

    def _ensure_seg2d_raw_table(self, conn: sqlite3.Connection):
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS seg2d_raw (
                image_rel  TEXT PRIMARY KEY,
                raw_rel    TEXT NOT NULL,
                updated_at INTEGER
            );
            """
        )
        cols = self._columns(conn, "seg2d_raw")
        for col in ("seq", "cam_idx", "stem"):
            if col not in cols:
                conn.execute(f"ALTER TABLE seg2d_raw ADD COLUMN {col} TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS seg2d_raw_seq_stem ON seg2d_raw(seq, stem);")
        conn.commit()

    def _ensure_gen_dir_table(self, conn: sqlite3.Connection):
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gen_dir (
                image_rel  TEXT PRIMARY KEY,
                dir_rel    TEXT NOT NULL,
                updated_at INTEGER
            );
            """
        )
        cols = self._columns(conn, "gen_dir")
        for col in ("seq", "cam_idx", "stem"):
            if col not in cols:
                conn.execute(f"ALTER TABLE gen_dir ADD COLUMN {col} TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS gen_dir_seq_stem ON gen_dir(seq, stem);")
        conn.commit()

    # ---------- 默认命名 ----------
    def _default_name(self, image_path: str, ext: str) -> str:
        p = Path(image_path)
        stem = p.stem
        seq, cam_idx = self._split_seq_cam(p)
        if not seq or not cam_idx:
            raise ValueError(f"无法从路径中解析序列/相机：{image_path}")
        if ext and not ext.startswith("."):
            ext = "." + ext
        return f"{seq}_cam{cam_idx}_{stem}{ext}"

    def default_json_name(self, image_path: str) -> str:
        return self._default_name(image_path, ".json")

    def default_json_path(self, image_path: str) -> Path:
        if not self.labels_root:
            raise ValueError("labels_root 未配置")
        return self.labels_root / self.default_json_name(image_path)

    def default_seg_name(self, image_path: str, ext: str = ".png") -> str:
        return self._default_name(image_path, ext)


    def default_seg3d_name(self, image_path: str, ext: str = ".npy") -> str:
        return self._default_name(image_path, ext)

    # ---------- annotations (JSON) ----------
    def upsert(self, image_path: str, json_path: str) -> None:
        img_abs = Path(image_path).resolve()
        json_abs = Path(json_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        conn = self._connect_create(db_path)
        with conn:
            self._ensure_annotations_table(conn)
            seq, cam_idx = self._split_seq_cam(img_abs)
            conn.execute(
                "REPLACE INTO annotations(image_rel, json_rel, updated_at, seq, cam_idx, stem) VALUES (?,?,?,?,?,?)",
                (
                    self._rel_to_root(img_abs, root),
                    self._rel_to_root(json_abs, root),
                    int(time.time()),
                    seq or "",
                    cam_idx or "",
                    img_abs.stem,
                ),
            )

    def resolve(self, image_path: str) -> str:
        img_abs = Path(image_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        try:
            conn = self._connect_rw(db_path)
        except sqlite3.OperationalError:
            raise FileNotFoundError(f"未找到映射数据库：{db_path}")
        with conn:
            if not self._table_exists(conn, "annotations"):
                raise FileNotFoundError("数据库缺少表 annotations")
            cur = conn.execute(
                "SELECT json_rel FROM annotations WHERE image_rel=?",
                (self._rel_to_root(img_abs, root),),
            )
            row = cur.fetchone()
        if not row:
            raise FileNotFoundError(f"数据库中没有该图像的标注映射：{image_path}")
        out_abs = (root / row[0]).resolve()
        if not out_abs.exists():
            raise FileNotFoundError(f"数据库中记录的 JSON 不存在：{out_abs}")
        return str(out_abs)

    def list_annotations(self, any_image_in_dataset: str) -> list:
        """查询该数据集下当前相机的标注记录，返回 json_rel 列表（不检查文件是否存在）。"""
        img_abs = Path(any_image_in_dataset).resolve()
        db_path = self._db_path_for(img_abs)
        seq, cam_idx = self._split_seq_cam(img_abs)
        try:
            conn = self._connect_rw(db_path)
        except sqlite3.OperationalError:
            return []
        with conn:
            if not self._table_exists(conn, "annotations"):
                return []
            if seq and cam_idx:
                rows = conn.execute(
                    "SELECT json_rel FROM annotations WHERE seq=? AND cam_idx=?",
                    (seq, cam_idx),
                ).fetchall()
            else:
                rows = conn.execute("SELECT json_rel FROM annotations").fetchall()
        return [r[0] for r in rows]

    def delete_annotation(self, json_basename: str, any_image_in_dataset: str) -> None:
        """删除指定标注：从数据库移除记录，从磁盘删除 JSON 文件。"""
        img_abs = Path(any_image_in_dataset).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        try:
            conn = self._connect_rw(db_path)
        except sqlite3.OperationalError:
            return
        with conn:
            if not self._table_exists(conn, "annotations"):
                return
            # 查出 json_rel 以便删磁盘文件
            cur = conn.execute(
                "SELECT json_rel FROM annotations WHERE json_rel LIKE ?",
                (f"%{json_basename}",),
            )
            rows = cur.fetchall()
            for row in rows:
                abs_path = (root / row[0]).resolve()
                try:
                    abs_path.unlink()
                except FileNotFoundError:
                    pass
            conn.execute(
                "DELETE FROM annotations WHERE json_rel LIKE ?",
                (f"%{json_basename}",),
            )

    # ---------- seg2d ----------
    def upsert_seg(self, image_path: str, seg_path: str) -> None:
        img_abs = Path(image_path).resolve()
        seg_abs = Path(seg_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        conn = self._connect_create(db_path)
        with conn:
            self._ensure_seg2d_table(conn)
            seq, cam_idx = self._split_seq_cam(img_abs)
            conn.execute(
                "REPLACE INTO seg2d(image_rel, seg_rel, updated_at, seq, cam_idx, stem) VALUES (?,?,?,?,?,?)",
                (
                    self._rel_to_root(img_abs, root),
                    self._rel_to_root(seg_abs, root),
                    int(time.time()),
                    seq or "",
                    cam_idx or "",
                    img_abs.stem,
                ),
            )

    def resolve_seg(self, image_path: str) -> str:
        img_abs = Path(image_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        try:
            conn = self._connect_rw(db_path)
        except sqlite3.OperationalError:
            raise FileNotFoundError(f"未找到映射数据库：{db_path}")
        with conn:
            if not self._table_exists(conn, "seg2d"):
                raise FileNotFoundError("数据库缺少表 seg2d")
            cur = conn.execute(
                "SELECT seg_rel FROM seg2d WHERE image_rel=?",
                (self._rel_to_root(img_abs, root),),
            )
            row = cur.fetchone()
        if not row:
            raise FileNotFoundError(f"数据库中没有该图像的分割结果映射：{image_path}")
        out_abs = (root / row[0]).resolve()
        if not out_abs.exists():
            raise FileNotFoundError(f"数据库中记录的分割图不存在：{out_abs}")
        return str(out_abs)


    def upsert_seg3d(self, image_path: str, pseudo3d_path: str) -> None:
        img_abs = Path(image_path).resolve()
        pseudo_abs = Path(pseudo3d_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        conn = self._connect_create(db_path)
        with conn:
            self._ensure_seg3d_table(conn)
            seq, cam_idx = self._split_seq_cam(img_abs)
            conn.execute(
                "REPLACE INTO seg3d(image_rel, pseudo_rel, updated_at, seq, cam_idx, stem) VALUES (?,?,?,?,?,?)",
                (
                    self._rel_to_root(img_abs, root),
                    self._rel_to_root(pseudo_abs, root),
                    int(time.time()),
                    seq or "",
                    cam_idx or "",
                    img_abs.stem,
                ),
            )

    def resolve_seg3d(self, image_path: str) -> str:
        img_abs = Path(image_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        try:
            conn = self._connect_rw(db_path)
        except sqlite3.OperationalError:
            raise FileNotFoundError(f"未找到映射数据库：{db_path}")
        with conn:
            if not self._table_exists(conn, "seg3d"):
                raise FileNotFoundError("数据库缺少表 seg3d")
            cur = conn.execute(
                "SELECT pseudo_rel FROM seg3d WHERE image_rel=?",
                (self._rel_to_root(img_abs, root),),
            )
            row = cur.fetchone()
        if not row:
            raise FileNotFoundError(f"数据库中没有该图像的 3D 投影映射：{image_path}")
        out_abs = (root / row[0]).resolve()
        if not out_abs.exists():
            raise FileNotFoundError(f"数据库记录的 3D 投影文件不存在：{out_abs}")
        return str(out_abs)


    def list_seg3d(self, image_path: str, only_existing: bool = True):
        """
        给定该帧任意一张原始图像路径，返回此帧所有相机的 3D 伪标签(.npy)路径列表（按 cam_idx 升序）。
        默认只返回磁盘上实际存在的文件。
        """
        img_abs = Path(image_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        try:
            conn = self._connect_rw(db_path)
        except sqlite3.OperationalError:
            return []

        seq, _ = self._split_seq_cam(img_abs)
        stem = img_abs.stem
        if not seq:
            return []

        with conn:
            if not self._table_exists(conn, "seg3d"):
                return []
            rows = conn.execute(
                "SELECT pseudo_rel, cam_idx FROM seg3d WHERE seq=? AND stem=?",
                (seq, stem),
            ).fetchall()

        def cam_key(row):
            try:
                return int(row[1]) if row[1] not in (None, "") else 10**9
            except Exception:
                return 10**9

        paths = [str((root / r[0]).resolve()) for r in sorted(rows, key=cam_key)]
        return [p for p in paths if Path(p).exists()] if only_existing else paths

    # ---------- ply3d ----------
    def upsert_ply3d(self, image_path: str, ply_path: str) -> None:
        img_abs = Path(image_path).resolve()
        ply_abs = Path(ply_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        conn = self._connect_create(db_path)
        with conn:
            self._ensure_ply3d_table(conn)
            seq, cam_idx = self._split_seq_cam(img_abs)
            conn.execute(
                "REPLACE INTO ply3d(image_rel, ply_rel, updated_at, seq, cam_idx, stem) VALUES (?,?,?,?,?,?)",
                (
                    self._rel_to_root(img_abs, root),
                    self._rel_to_root(ply_abs, root),
                    int(time.time()),
                    seq or "",
                    cam_idx or "",
                    img_abs.stem,
                ),
            )
    def list_seg3d(self, image_path: str, only_existing: bool = True):
        """
        给定该帧任意一张原始图像路径，返回此帧所有相机的 3D 伪标签(.npy)路径列表（按 cam_idx 升序）。
        默认只返回磁盘上实际存在的文件。
        """
        img_abs = Path(image_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        try:
            conn = self._connect_rw(db_path)
        except sqlite3.OperationalError:
            return []

        seq, _ = self._split_seq_cam(img_abs)
        stem = img_abs.stem
        if not seq:
            return []

        with conn:
            if not self._table_exists(conn, "seg3d"):
                return []
            rows = conn.execute(
                "SELECT pseudo_rel, cam_idx FROM seg3d WHERE seq=? AND stem=?",
                (seq, stem),
            ).fetchall()

        def cam_key(row):
            try:
                return int(row[1]) if row[1] not in (None, "") else 10**9
            except Exception:
                return 10**9

        paths = [str((root / r[0]).resolve()) for r in sorted(rows, key=cam_key)]
        return [p for p in paths if Path(p).exists()] if only_existing else paths

    def resolve_ply3d(self, image_path: str) -> str:
        img_abs = Path(image_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        try:
            conn = self._connect_rw(db_path)
        except sqlite3.OperationalError:
            raise FileNotFoundError(f"未找到映射数据库：{db_path}")
        with conn:
            if not self._table_exists(conn, "ply3d"):
                raise FileNotFoundError("数据库缺少表 ply3d")
            cur = conn.execute(
                "SELECT ply_rel FROM ply3d WHERE image_rel=?",
                (self._rel_to_root(img_abs, root),),
            )
            row = cur.fetchone()
        if not row:
            raise FileNotFoundError(f"数据库中没有该图像的 PLY 映射：{image_path}")
        out_abs = (root / row[0]).resolve()
        if not out_abs.exists():
            raise FileNotFoundError(f"数据库记录的 PLY 文件不存在：{out_abs}")
        return str(out_abs)

    # ---------- JSON 文件便捷操作 ----------
    def save(self, image_path: str, click_data: list) -> str:
        out_path = self.default_json_path(image_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(click_data, f, indent=2, ensure_ascii=False)
        self.upsert(image_path, str(out_path))
        return str(out_path)

    def update(self, image_path: str, click_data: list) -> str:
        json_path = Path(self.resolve(image_path))
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(click_data, f, indent=2, ensure_ascii=False)
        self.upsert(image_path, str(json_path))
        return str(json_path)

    def load(self, image_path: str) -> list:
        json_path = self.resolve(image_path)
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ---------- seg2d_raw (raw class-id .npy used by repair toolbar) ----------
    def upsert_seg2d_raw(self, image_path: str, raw_npy_path: str) -> None:
        img_abs = Path(image_path).resolve()
        raw_abs = Path(raw_npy_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        conn = self._connect_create(db_path)
        with conn:
            self._ensure_seg2d_raw_table(conn)
            seq, cam_idx = self._split_seq_cam(img_abs)
            conn.execute(
                "REPLACE INTO seg2d_raw(image_rel, raw_rel, updated_at, seq, cam_idx, stem) VALUES (?,?,?,?,?,?)",
                (
                    self._rel_to_root(img_abs, root),
                    self._rel_to_root(raw_abs, root),
                    int(time.time()),
                    seq or "",
                    cam_idx or "",
                    img_abs.stem,
                ),
            )

    def resolve_seg2d_raw(self, image_path: str) -> str:
        img_abs = Path(image_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        try:
            conn = self._connect_rw(db_path)
        except sqlite3.OperationalError:
            raise FileNotFoundError(f"未找到映射数据库：{db_path}")
        with conn:
            if not self._table_exists(conn, "seg2d_raw"):
                raise FileNotFoundError("数据库缺少表 seg2d_raw")
            cur = conn.execute(
                "SELECT raw_rel FROM seg2d_raw WHERE image_rel=?",
                (self._rel_to_root(img_abs, root),),
            )
            row = cur.fetchone()
        if not row:
            raise FileNotFoundError(f"数据库中没有该图像的 raw 2D 标签映射：{image_path}")
        out_abs = (root / row[0]).resolve()
        if not out_abs.exists():
            raise FileNotFoundError(f"数据库记录的 raw 2D 标签不存在：{out_abs}")
        return str(out_abs)

    # ---------- gen_dir (generative pipeline output dir) ----------
    def upsert_gen_dir(self, image_path: str, gen_dir: str) -> None:
        img_abs = Path(image_path).resolve()
        dir_abs = Path(gen_dir).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        conn = self._connect_create(db_path)
        with conn:
            self._ensure_gen_dir_table(conn)
            seq, cam_idx = self._split_seq_cam(img_abs)
            conn.execute(
                "REPLACE INTO gen_dir(image_rel, dir_rel, updated_at, seq, cam_idx, stem) VALUES (?,?,?,?,?,?)",
                (
                    self._rel_to_root(img_abs, root),
                    self._rel_to_root(dir_abs, root),
                    int(time.time()),
                    seq or "",
                    cam_idx or "",
                    img_abs.stem,
                ),
            )

    def resolve_gen_dir(self, image_path: str) -> str:
        img_abs = Path(image_path).resolve()
        db_path = self._db_path_for(img_abs)
        root = self._find_dataset_root(img_abs)
        try:
            conn = self._connect_rw(db_path)
        except sqlite3.OperationalError:
            raise FileNotFoundError(f"未找到映射数据库：{db_path}")
        with conn:
            if not self._table_exists(conn, "gen_dir"):
                raise FileNotFoundError("数据库缺少表 gen_dir")
            cur = conn.execute(
                "SELECT dir_rel FROM gen_dir WHERE image_rel=?",
                (self._rel_to_root(img_abs, root),),
            )
            row = cur.fetchone()
        if not row:
            raise FileNotFoundError(f"数据库中没有该图像的 gen_dir 映射：{image_path}")
        out_abs = (root / row[0]).resolve()
        if not out_abs.exists():
            raise FileNotFoundError(f"数据库记录的 gen_dir 不存在：{out_abs}")
        return str(out_abs)

    def list_frames_after(self, image_path: str, n: int) -> list:
        """Return paths of the next *n* frames after *image_path* in the same camera dir.

        Frames are matched by file extension and sorted by stem (zero-padded names
        like 000000.png sort lexicographically == numerically).
        """
        img_abs = Path(image_path).resolve()
        folder  = img_abs.parent
        ext     = img_abs.suffix.lower()
        all_frames = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ext
        )
        stems = [p.stem for p in all_frames]
        try:
            idx = stems.index(img_abs.stem)
        except ValueError:
            return []
        return [str(p) for p in all_frames[idx + 1: idx + 1 + n]]


    def list_all_frames_after(self, image_path: str) -> list:
        """Return all frames in the same camera dir after *image_path*, sorted."""
        img_abs = Path(image_path).resolve()
        folder  = img_abs.parent
        ext     = img_abs.suffix.lower()
        all_frames = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ext
        )
        stems = [p.stem for p in all_frames]
        try:
            idx = stems.index(img_abs.stem)
        except ValueError:
            return []
        return [str(p) for p in all_frames[idx + 1:]]

    def list_frames_with_seg2d_raw_after(self, image_path: str) -> list:
        """Return frames after *image_path* that have a seg2d_raw DB entry."""
        result = []
        for frame in self.list_all_frames_after(image_path):
            try:
                self.resolve_seg2d_raw(frame)
                result.append(frame)
            except FileNotFoundError:
                pass
        return result

    # 预留：未来可通过 self.current_file 取更多路径信息
    def get_path_info(self, image_path: str):
        raise NotImplementedError("TODO: 扩展 path 查询接口")
