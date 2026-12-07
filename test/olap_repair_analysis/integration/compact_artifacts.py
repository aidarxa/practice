#!/usr/bin/env python3
"""Сначала список, затем точечная очистка: исходные данные сохраняются в проверенном zstd."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build/olap-repair-analysis"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path):
    path = Path(path).absolute()
    if path.is_symlink() or not path.is_relative_to(BUILD) or path.resolve() != path:
        raise ValueError("Разрешены только обычные файлы в build/olap-repair-analysis")
    return path


def action(path):
    if path.stat().st_size >= 8 * 1024**2:
        if path.name.startswith("ast-") and path.suffix == ".stdout":
            return "compress"
        if path.suffix in (".i64", ".values", ".bytes", ".offsets"):
            return "compress"
    if "modules" in path.relative_to(BUILD).parts and path.suffix in (".o", ".so"):
        return "remove-module-binary"
    return None


def scan(roots):
    result = []
    for root in roots:
        root = checked(root)
        if root == BUILD or not root.is_dir():
            raise ValueError("Нужно указать конкретный старый каталог, не весь build")
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            checked(path)
            operation = action(path)
            if operation:
                stat = path.stat()
                result.append(dict(path=str(path), action=operation, bytes=stat.st_size,
                                   mtime_ns=stat.st_mtime_ns, sha256=digest(path)))
    if len({item["path"] for item in result}) != len(result):
        raise ValueError("Корни пересекаются")
    return result


def archive_digest(path):
    process = subprocess.Popen(["zstd", "-d", "-q", "-c", "--", str(path)], stdout=subprocess.PIPE)
    with process.stdout as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    if process.wait():
        raise RuntimeError("Не удалось проверить zstd")
    return value


def apply(items, log):
    with log.open("x") as stream:
        for item in items:
            path = checked(item["path"])
            archive = Path(str(path) + ".zst")
            if not path.exists():
                removed_module = item["action"] == "remove-module-binary" and \
                    "modules" in path.relative_to(BUILD).parts and path.suffix in (".o", ".so")
                archived = item["action"] == "compress" and archive.is_file() and \
                    checked(archive) == archive and archive_digest(archive) == item["sha256"]
                if not removed_module and not archived:
                    raise ValueError("Исходный файл исчез без проверенного архива")
                stream.write(json.dumps(dict(path=str(path), status="already-complete"), ensure_ascii=False) + "\n")
                stream.flush()
                continue
            before = path.stat()
            if (before.st_size, before.st_mtime_ns) != (item["bytes"], item["mtime_ns"]) or digest(path) != item["sha256"]:
                raise ValueError("Файл изменился после составления списка")
            if action(path) != item["action"]:
                raise ValueError("Операция не соответствует разрешённому виду файла")
            if item["action"] == "compress":
                checked(archive)
                if not archive.exists():
                    subprocess.run(["zstd", "-T2", "-3", "-q", "--keep", "--", str(path)], check=True)
                if archive_digest(archive) != item["sha256"]:
                    raise ValueError("Архив не совпал с исходным содержимым")
                record = dict(item, archive=str(archive), archive_bytes=archive.stat().st_size,
                              archive_sha256=digest(archive), raw_sha256_verified=True)
            elif item["action"] == "remove-module-binary" and action(path) == item["action"]:
                record = dict(item, reason="Старый SQL-модуль: исходник/команды/замеры сохраняются")
            else:
                raise ValueError("Неподдержанная операция очистки")
            current = path.stat()
            if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) != (
                    before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns):
                raise ValueError("Файл изменился во время упаковки")
            stream.write(json.dumps(dict(record, status="verified-before-unlink"), ensure_ascii=False) + "\n")
            stream.flush()
            path.unlink()
            stream.write(json.dumps(dict(path=str(path), status="original-removed"), ensure_ascii=False) + "\n")
            stream.flush()
            print(item["action"], path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scan", "apply"))
    parser.add_argument("--root", type=Path, action="append", default=[])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.mode == "scan":
        with args.manifest.open("x") as out:
            json.dump(scan(args.root), out, ensure_ascii=False, indent=2)
            out.write("\n")
    else:
        if args.log is None:
            raise ValueError("Для очистки нужен новый --log")
        apply(json.loads(args.manifest.read_text()), args.log)


if __name__ == "__main__":
    main()
