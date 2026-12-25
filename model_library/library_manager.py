"""Stage 11: Model Library, Project Management, Metadata, Search, and Export History."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any, Dict, List, Optional
import uuid


class ModelLibraryManager:
    """Tracks generated 3D assets, project folders, inputs, outputs, and export history."""

    def __init__(self, core: Any):
        self.core = core
        self.root = core.config.path("model_library_dir")
        self.assets_root = self.root / "assets"
        self.db_path = self.root / "catalog.db"
        self.root.mkdir(parents=True, exist_ok=True)
        self.assets_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    project TEXT NOT NULL DEFAULT 'default',
                    source_type TEXT NOT NULL,
                    prompt TEXT,
                    mesh_path TEXT NOT NULL,
                    input_path TEXT,
                    preview_path TEXT,
                    tags TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS export_history (
                    export_id TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL,
                    target TEXT NOT NULL,
                    format TEXT NOT NULL,
                    export_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (asset_id) REFERENCES assets(asset_id) ON DELETE CASCADE
                );
                """
            )

    def create_project(self, project_name: str) -> Path:
        safe = self.core.files.sanitize_filename(project_name, fallback="default")
        proj_dir = self.assets_root / safe
        for sub in ("inputs", "outputs", "exports"):
            (proj_dir / sub).mkdir(parents=True, exist_ok=True)
        return proj_dir

    def list_projects(self) -> List[Dict[str, Any]]:
        """Return project folders and their catalogued asset counts."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT project, COUNT(*) AS asset_count, MAX(created_at) AS last_asset_at "
                "FROM assets GROUP BY project ORDER BY project COLLATE NOCASE"
            ).fetchall()
        counts = {str(row["project"]): row for row in rows}
        projects = []
        for folder in sorted((p for p in self.assets_root.iterdir() if p.is_dir()), key=lambda p: p.name.casefold()):
            row = counts.get(folder.name)
            projects.append({
                "name": folder.name,
                "path": str(folder),
                "asset_count": int(row["asset_count"]) if row else 0,
                "last_asset_at": row["last_asset_at"] if row else None,
            })
        return projects

    def register_asset(
        self,
        name: str,
        source_type: str,
        mesh_path: Path | str,
        project: Optional[str] = None,
        prompt: Optional[str] = None,
        input_path: Optional[Path | str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        copy_into_library: bool = True,
    ) -> Dict[str, Any]:
        src_mesh = Path(mesh_path).resolve()
        if not src_mesh.is_file():
            raise FileNotFoundError(f"Cannot register missing mesh in library: {src_mesh}")

        asset_id = f"asset_{uuid.uuid4().hex[:10]}"
        active_project = project
        if active_project is None:
            active_project = self.core.config.get("library.active_project", "default")
        safe_project = self.core.files.sanitize_filename(str(active_project or "default"), fallback="default")
        safe_name = self.core.files.sanitize_filename(name, fallback=asset_id)
        asset_dir = self.assets_root / safe_project / asset_id
        asset_dir.mkdir(parents=True, exist_ok=True)

        try:
            stored_mesh = src_mesh
            if copy_into_library:
                stored_mesh = asset_dir / f"{safe_name}{src_mesh.suffix.lower()}"
                if src_mesh != stored_mesh:
                    shutil.copy2(src_mesh, stored_mesh)

            stored_input = None
            if input_path and Path(input_path).is_file():
                inp = Path(input_path).resolve()
                if copy_into_library:
                    stored_input_p = asset_dir / f"input{inp.suffix.lower()}"
                    shutil.copy2(inp, stored_input_p)
                    stored_input = str(stored_input_p)
                else:
                    stored_input = str(inp)

            created_at = datetime.now(timezone.utc).isoformat()
            meta = dict(metadata or {})
            meta["sha256"] = self.core.files.sha256(stored_mesh)
            meta["size_bytes"] = stored_mesh.stat().st_size
            meta["original_mesh_path"] = str(src_mesh)

            record = {
                "asset_id": asset_id,
                "name": safe_name,
                "project": safe_project,
                "source_type": source_type,
                "prompt": prompt or "",
                "mesh_path": str(stored_mesh),
                "input_path": stored_input,
                "preview_path": stored_input,
                "tags": tags or [source_type, safe_project],
                "metadata": meta,
                "created_at": created_at,
            }

            (asset_dir / "metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO assets (asset_id, name, project, source_type, prompt, mesh_path, input_path, preview_path, tags, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        asset_id,
                        safe_name,
                        safe_project,
                        source_type,
                        prompt or "",
                        str(stored_mesh),
                        stored_input,
                        stored_input,
                        json.dumps(record["tags"]),
                        json.dumps(meta),
                        created_at,
                    ),
                )
        except Exception:
            # Roll back every file copied for this new asset if persistence fails.
            if asset_dir.is_dir():
                shutil.rmtree(asset_dir, ignore_errors=True)
            raise
        return record

    def record_export(self, asset_id: str, target: str, fmt: str, export_path: Path | str) -> Dict[str, Any]:
        export_id = f"exp_{uuid.uuid4().hex[:10]}"
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO export_history (export_id, asset_id, target, format, export_path, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (export_id, asset_id, target, fmt, str(export_path), created_at),
            )
        return {
            "export_id": export_id,
            "asset_id": asset_id,
            "target": target,
            "format": fmt,
            "export_path": str(export_path),
            "created_at": created_at,
        }

    def list_assets(
        self,
        query: str = "",
        project: Optional[str] = None,
        source_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM assets WHERE 1=1"
        args: List[Any] = []
        if query:
            like = f"%{query.strip()}%"
            sql += " AND (name LIKE ? OR prompt LIKE ? OR tags LIKE ?)"
            args.extend([like, like, like])
        if project:
            sql += " AND project = ?"
            args.append(project)
        if source_type:
            sql += " AND source_type = ?"
            args.append(source_type)
        sql += " ORDER BY created_at DESC LIMIT ?"
        try:
            safe_limit = int(limit)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Asset listing limit must be an integer from 1 to 500.") from exc
        if isinstance(limit, bool) or not 1 <= safe_limit <= 500:
            raise ValueError("Asset listing limit must be an integer from 1 to 500.")
        args.append(safe_limit)

        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def get_asset(self, asset_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM assets WHERE asset_id = ?", (asset_id,)).fetchone()
            if not row:
                return None
            exports = conn.execute(
                "SELECT * FROM export_history WHERE asset_id = ? ORDER BY created_at DESC",
                (asset_id,),
            ).fetchall()
        item = self._row_to_dict(row)
        item["export_history"] = [dict(e) for e in exports]
        return item

    def verify_asset(self, asset_id: str) -> Dict[str, Any]:
        """Verify that a catalogued mesh still exists and matches its recorded SHA-256."""
        item = self.get_asset(asset_id)
        if item is None:
            return {"asset_id": asset_id, "exists": False, "valid": False, "reason": "Asset is not in the catalog."}
        mesh_path = Path(item["mesh_path"])
        if not mesh_path.is_file():
            return {"asset_id": asset_id, "exists": False, "valid": False, "mesh_path": str(mesh_path), "reason": "Mesh file is missing."}
        try:
            actual_hash = self.core.files.sha256(mesh_path)
            actual_size = mesh_path.stat().st_size
        except OSError as exc:
            return {
                "asset_id": asset_id,
                "exists": True,
                "valid": False,
                "mesh_path": str(mesh_path),
                "reason": f"Mesh file could not be read for integrity verification: {type(exc).__name__}: {exc}",
            }
        metadata = item.get("metadata") or {}
        expected_hash = str(metadata.get("sha256") or "")
        try:
            expected_size = int(metadata.get("size_bytes") or 0)
        except (TypeError, ValueError, OverflowError):
            expected_size = -1
        hash_matches = bool(expected_hash) and actual_hash == expected_hash
        size_matches = expected_size >= 0 and expected_size == actual_size
        return {
            "asset_id": asset_id,
            "exists": True,
            "valid": hash_matches and size_matches,
            "mesh_path": str(mesh_path),
            "sha256_matches": hash_matches,
            "size_matches": size_matches,
            "actual_sha256": actual_hash,
            "expected_sha256": expected_hash,
            "actual_size_bytes": actual_size,
            "expected_size_bytes": expected_size,
            "reason": "Asset integrity verified." if hash_matches and size_matches else "Mesh content differs from the catalogued integrity record.",
        }

    def delete_asset(self, asset_id: str) -> bool:
        item = self.get_asset(asset_id)
        if not item:
            return False
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM export_history WHERE asset_id = ?", (asset_id,))
            conn.execute("DELETE FROM assets WHERE asset_id = ?", (asset_id,))
        asset_dir = (self.assets_root / item["project"] / asset_id).resolve()
        assets_root = self.assets_root.resolve()
        # Catalog metadata must never be able to turn an asset deletion into
        # removal of an arbitrary path outside the managed library.
        if asset_dir != assets_root and asset_dir.is_relative_to(assets_root) and asset_dir.is_dir():
            shutil.rmtree(asset_dir, ignore_errors=True)
        return True

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "asset_id": row["asset_id"],
            "name": row["name"],
            "project": row["project"],
            "source_type": row["source_type"],
            "prompt": row["prompt"],
            "mesh_path": row["mesh_path"],
            "input_path": row["input_path"],
            "preview_path": row["preview_path"],
            "tags": json.loads(row["tags"] or "[]"),
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "created_at": row["created_at"],
        }
