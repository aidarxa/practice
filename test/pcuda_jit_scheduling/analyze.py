#!/usr/bin/env python3
"""После всей серии: независимые ответы, интервалы, парные разности и исходники модулей."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
from run import baseline, VARIANTS

Oracle = baseline.load("jit_scheduling_validator", "test/pcuda_jit_scheduling/validate.py").Oracle

FIELDS = {
    "summary_ms": "total_query_ms", "execute_ms": "generated_execute_ms",
    "fetch_ms": "host_fetch_ms", "prepare_ms": "prepare_ms", "codegen_ms": "codegen_ms",
    "compile_ms": "compile_ms", "load_ms": "library_load_ms",
    "sql_to_pcuda_ms": "sql_to_pcuda_ms",
}


def spread(values):
    return dict(values=values, median=statistics.median(values), minimum=min(values), maximum=max(values))


def sources(directory):
    result = Counter()
    for path in directory.rglob("*.cpp"):
        identity = path.stem
        if len(identity) != 64 or any(ch not in "0123456789abcdef" for ch in identity):
            raise ValueError("Неизвестный исходник SQL-модуля")
        code = path.read_text().replace(identity, "@module_identity@")
        result[hashlib.sha256(code.encode()).hexdigest()] += 1
    if not result:
        raise ValueError("Нет сгенерированных исходников")
    return result


def parse_measurement(text, metrics_parser, expected_model):
    metric = metrics_parser.normalize_timing_record(metrics_parser.parse_metrics(text))
    if metric.get("reported_timing_model") != expected_model:
        raise ValueError("Неверная модель времени")
    if expected_model.endswith("overlap-exp-v1") and any(
            metric[key] is not None for key in metrics_parser.DERIVED_TIMING_FIELDS):
        raise ValueError("Перекрывающиеся интервалы сложены")
    return metric


def trace_observations(directory, traced):
    files = {kind: sorted(directory.rglob("*." + kind + ".json")) for kind in ("clang", "lld")}
    if traced and (not files["clang"] or len(files["clang"]) != len(files["lld"])):
        raise ValueError("Неполная Clang/LLD диагностика")
    if not traced and any(files.values()):
        raise ValueError("Диагностика попала в plain процесс")
    summaries = {}
    for kind, paths in files.items():
        records = [baseline.trace_summary(path) for path in paths]
        summaries[kind] = {
            field: dict(files=sum(field in record for record in records),
                        sum_ms=sum(record[field] for record in records) if all(
                            field in record for record in records) else None)
            for field in sorted({field for record in records for field in record})}
    return {kind: len(paths) for kind, paths in files.items()}, summaries


def paired_difference(left, right, fields):
    a = {record["block"]: record["metrics"] for record in left}
    b = {record["block"]: record["metrics"] for record in right}
    if a.keys() != b.keys() or len(a) != len(left) or len(b) != len(right):
        raise ValueError("Непарные или повторные условия")
    differences = {key: spread([b[block][key] - a[block][key] for block in sorted(a)]) for key in fields}
    return differences, sum(b[block]["summary_ms"] < a[block]["summary_ms"] for block in a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not (source / "collection-complete.json").is_file():
        raise ValueError("Сбор ещё не окончен")
    output.mkdir()
    series = json.loads((source / "series.json").read_text())
    oracle = Oracle(json.loads(args.reference.read_text()))
    cases = {case["id"]: case for case in series["cases"]}
    metrics_parser = oracle.timing
    fields = dict(FIELDS)
    fields.update({key: key for key in metrics_parser.MODULE_TIMING_FIELDS})
    process_records, answers, groups = [], [], defaultdict(list)
    module_bodies = {}
    for directory in sorted((source / "processes").iterdir()):
        if not directory.is_dir():
            continue
        command = json.loads((directory / "command.json").read_text())
        if json.loads((directory / "exit.json").read_text())["returncode"] != 0:
            raise ValueError("Неуспешный процесс: " + directory.name)
        job = command["job"]
        stdout = (directory / "stdout.txt").read_text()
        # This collector merges stderr into stdout to keep diagnostic lines in order.
        if metrics_parser.has_process_crash_marker(stdout):
            raise ValueError("Ошибка GPU/runtime: " + directory.name)
        pieces = baseline.segments(stdout, 9)
        measurements = []
        observations = {}
        expected_model = "pcuda-modules-overlap-exp-v1" if VARIANTS[job["variant"]]["overlap"] else "pcuda-modules-v1"
        for trial in range(9):
            text = pieces[trial] or ""
            answer = oracle.check(cases[job["case_id"]], text, trial > 0)
            metric = parse_measurement(text, metrics_parser, expected_model)
            measurements.append({target: metric[field] for target, field in fields.items()})
            if not trial:
                observations = {key: metric.get(key) for key in metrics_parser.OBSERVATION_TIMING_FIELDS}
            answers.append(dict(answer, process=directory.name, trial=trial))
        observer = json.loads((directory / "first-result.json").read_text())
        traces, trace_times = trace_observations(directory / "modules", job["traces"])
        process_records.append(dict(job, directory=directory.name, observer=observer,
                                    observations=observations, trace_files=traces, trace_intervals=trace_times,
                                    native_process=baseline.read_time(directory / "native.time.json"),
                                    measurements=measurements, timing_model=expected_model))
        for phase, values in (("first", measurements[0]), ("warm", {
                key: statistics.median([metric[key] for metric in measurements[1:]]) for key in fields})):
            groups[(job["query"], job["variant"], job["traces"], phase)].append(dict(block=job["block"], metrics=values))
        module_bodies[directory.name] = sources(directory / "modules")
        result = output / "results" / directory.name
        result.mkdir(parents=True)
        for trial, metric in enumerate(measurements):
            baseline.write_json(result / (str(trial) + ".json"), metric)
    if len(process_records) != series["processes"] or len(answers) != series["results"]:
        raise ValueError("Неполная серия")
    job_fields = ("block", "case_id", "query", "variant", "traces")
    actual_jobs = Counter(json.dumps({key: record[key] for key in job_fields}, sort_keys=True) for record in process_records)
    if actual_jobs != Counter(json.dumps(job, sort_keys=True) for job in series["jobs"]):
        raise ValueError("Расписание процессов не совпало")
    oracle.projections(answers)
    aggregates = []
    for (query, variant, traces, phase), records in sorted(groups.items()):
        aggregates.append(dict(query=query, variant=variant, traces=traces, phase=phase, n=len(records),
                               metrics={key: spread([record["metrics"][key] for record in records]) for key in fields}))
    comparisons = []
    for query in sorted({key[0] for key in groups}):
        for before, after, label in (("batch", "reuse", "combined"), ("batch", "queue", "queue"),
                                     ("queue", "overlap", "overlap"), ("overlap", "reuse", "reuse")):
            for traces in (False, True):
                for phase in ("first", "warm"):
                    left = groups.get((query, before, traces, phase))
                    right = groups.get((query, after, traces, phase))
                    if left is None or right is None:
                        continue
                    differences, faster = paired_difference(left, right, fields)
                    comparisons.append(dict(query=query, effect=label, before=before, after=after,
                        traces=traces, phase=phase, differences=differences,
                        summary_pairs_faster=faster,
                        first_execute_same_boundary=phase != "first" or
                            VARIANTS[before]["overlap"] == VARIANTS[after]["overlap"]))
    equality = []
    for record in process_records:
        query = record["query"]
        reference = next(item for item in process_records if item["query"] == query and
                         item["variant"] == "batch" and item["block"] == 0 and not item["traces"])
        value = module_bodies[record["directory"]]
        if value != module_bodies[reference["directory"]]:
            raise ValueError("Изменились GPU-исходники помимо module identity: " + query)
        equality.append(dict(query=query, variant=record["variant"], process=record["directory"],
                             modules=sum(value.values()), equal=True))
    overhead, startup = [], []
    for query, variant in sorted({(record["query"], record["variant"]) for record in process_records}):
        for phase in ("first", "warm"):
            differences, _ = paired_difference(groups[query, variant, False, phase],
                                               groups[query, variant, True, phase], fields)
            overhead.append(dict(query=query, variant=variant, phase=phase,
                                 definition="traced minus plain, matched block", differences=differences))
        for traced in (False, True):
            records = [record for record in process_records if record["query"] == query and
                       record["variant"] == variant and record["traces"] == traced]
            startup.append(dict(query=query, variant=variant, traces=traced, n=len(records),
                observations={key: spread([record["observations"][key] for record in records])
                              for key in metrics_parser.OBSERVATION_TIMING_FIELDS},
                external={key: spread([record["observer"][key] for record in records])
                          for key in records[0]["observer"]},
                native_process={key: spread([record["native_process"][key] for record in records])
                                for key in records[0]["native_process"]}))
    for name, value in (("processes", process_records), ("answers", answers),
                        ("aggregates", aggregates), ("comparisons", comparisons), ("module-equality", equality),
                        ("trace-overhead", overhead), ("startup", startup)):
        baseline.write_json(output / (name + ".json"), value)
    report = dict(success=True, processes=len(process_records), correct_answers=len(answers),
                  warm_without_module_work=sum(answer["ready"] and answer["zero_module_work"] for answer in answers),
                  clang_traces=sum(record["trace_files"]["clang"] for record in process_records),
                  lld_traces=sum(record["trace_files"]["lld"] for record in process_records),
                  source_comparisons=len(equality),
                  scope="3 matched processes/trace mode; descriptive medians/ranges, not a significance claim; window=1000")
    baseline.write_json(output / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
