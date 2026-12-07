#!/usr/bin/env python3
"""После всей серии: перевод штатных CLI-интервалов в прежнюю табличную схему."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "olap_bench/tools"))
import cold_baseline as baseline


def convert(text):
    parser = baseline.load("integrated_cli_metrics", "olap_bench/tools/run_olap_bench.py")
    metric = parser.parse_metrics(text)
    if "[ERROR]" in text or metric.get("reported_timing_model") != baseline.MODEL:
        raise ValueError("Отказ или неизвестная модель времени")
    mapping = dict(summary_ms="total_query_ms", execute_ms="generated_execute_ms",
                   fetch_ms="host_fetch_ms", codegen_ms="codegen_ms", compile_ms="compile_ms",
                   load_ms="library_load_ms", sql_to_pcuda_ms="sql_to_pcuda_ms",
                   prepare_ms="prepare_ms")
    result = {key: metric[source] for key, source in mapping.items()}
    for key in parser.MODULE_TIMING_FIELDS:
        result[key] = metric[key]
    for key in parser.OBSERVATION_TIMING_FIELDS:
        if key in metric:
            result[key] = metric[key]
    result.update(timing_model=baseline.MODEL, logical_rows=metric["rows_returned"],
                  copied_rows=metric.get("rows_shown", metric["rows_returned"]))
    result.update({key: metric["module_" + key + "_calls"] for key in baseline.EVENTS})
    return result


def measurements(text, count):
    pieces = baseline.segments(text, count)
    return [convert(pieces[index] or "") for index in range(count)]


def process_directories(source):
    return sorted(path for path in (source / "processes").iterdir() if path.is_dir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    if not (source / "collection-complete.json").is_file():
        raise ValueError("Серия ещё не завершена")
    series = json.loads((source / "series.json").read_text())
    converted = 0
    for directory in process_directories(source):
        command = json.loads((directory / "command.json").read_text())
        text = (directory / "stdout.txt").read_text()
        metrics = measurements(text, len(command["items"]))
        if len(metrics) != series["trials"]:
            raise ValueError("Неполный вывод")
        for metric in metrics:
            for key in ("startup_ms", "data_load_ms", "main_to_first_result_ms"):
                if key not in metric:
                    metric[key] = metrics[0][key]
        out = directory / "result"
        out.mkdir()
        for trial, metric in enumerate(metrics):
            if trial and any(metric[key] for key in baseline.EVENTS):
                raise ValueError("Повтор готовил или загружал модули")
            baseline.write_json(out / (str(trial) + ".json"), metric)
            converted += 1
    baseline.write_json(source / "conversion.json", dict(
        results=converted, source="Неизменённые stdout.txt штатного CLI",
        precision_ms=0.001, analyzed_after_collection=True))
    print("Преобразовано исполнений:", converted)


if __name__ == "__main__":
    main()
