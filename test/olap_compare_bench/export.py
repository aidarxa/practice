#!/usr/bin/env python3
"""Publish native timings/statuses; repeat result validation is explicitly waived."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess

import analyze
import run
import continuation


CONFIGS = (("clickhouse", "star"), ("clickhouse", "flat"), ("duckdb", "star"), ("duckdb", "flat"))


def number(value):
    return "—" if value is None else f"{value:.0f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--publish", type=Path, required=True)
    args = parser.parse_args()
    out, publish = args.out.resolve(), args.publish.resolve()
    policy = json.loads((out / "validation-policy.json").read_text())
    if policy.get("skip_result_validation") is not True:
        raise ValueError("This timing-only export requires the explicit user validation waiver")
    import timing_only
    timing_only.prepare_summary(out)
    series = json.loads((out / "series.json").read_text())
    collected = json.loads((out / "collection-complete.json").read_text())
    summary = json.loads((out / "analysis/summary.json").read_text())
    records = [json.loads(line) for line in (out / "analysis/attempts.jsonl").read_text().splitlines()]
    processes = [json.loads(path.read_text()) for path in out.glob("*/*/*/process.json")]
    evidence = publish / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    for name in ("summary.csv", "attempts.csv"):
        shutil.copyfile(out / "analysis" / name, evidence / name)
    for name in ("validation-policy.json", "validation-skipped.json"):
        shutil.copyfile(out / name, evidence / name)
    for name in ("cleanup.json", "host-compaction.json"):
        if (out.parent / name).exists():
            shutil.copyfile(out.parent / name, evidence / name)
    history_note = ""
    pause_path = out.parent / "overnight-pause-complete.json"
    if pause_path.exists():
        pause = json.loads(pause_path.read_text())
        resumes = [json.loads(path.read_text()) for path in sorted(
            out.parent.glob("night-resume-*/resume-request.json"))]
        run.write(evidence / "pause-resume.json", dict(pause=pause, resumes=resumes))
        history_note = f"""
Ночная пауза завершилась после **{pause['completed_instances']}/256**
экземпляров: активных БД не осталось. По следующей команде `continue`
запущены только два ещё не начатых экземпляра, старые 254 не повторялись.
Прежний лог сохранён в `night-resume-*/collect-resume-before-night.log`;
[история паузы/продолжения](evidence/pause-resume.json).
"""
    status_note = ""
    fix_path = out / "analysis/status-fix.json"
    if fix_path.exists():
        shutil.copyfile(fix_path, evidence / "status-fix.json")
        status_note = """
Первая публикация metadata ошибочно считала четыре частичных вывода DuckDB
выполненными запросами, хотя `deadline_fired=true`. Они переклассифицированы
в **timeout** без повторного SQL и без чтения payload. Исходные
`records.json`/журналы не изменялись, прежние таблицы сохранены в
`analysis/status-before-deadline-fix/`. Digest исходных native времён,
числа выведенных строк и SHA-256 выдач до/после совпал:
[status-fix.json](evidence/status-fix.json).
"""
    fields = ("engine", "variant", "position", "id", "time_ms", "status", "preload_profile",
              "native_metric", "independent_correctness", "cross_engine_correctness")
    session = [dict(
        engine=row["engine"], variant=row["variant"], position=row["session_first_position"],
        id=row["id"], time_ms=row.get("session_first_ms"), status=row["session_first_status"],
        preload_profile=row.get("session_first_preload_profile"),
        native_metric=row["native_metric"], independent_correctness=row["independent_correctness"],
        cross_engine_correctness=row["cross_engine_correctness"]) for row in summary["table"]]
    with (evidence / "long_session.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(session)
    observed = {(row["engine"], row["variant"], row["id"]): row for row in summary["table"]}
    isolated_lines, session_lines = [], []
    for position, query in enumerate(analyze.GROUPS, 1):
        isolated, long = [query], [str(position), query]
        for engine, variant in CONFIGS:
            row = observed[(engine, variant, query + "--s0")]
            if row["session_first_position"] != position:
                raise ValueError("SSB session order differs from frozen manifest")
            isolated += [number(row.get("cold_ms")), number(row.get("hot_median_ms"))]
            long.append(number(row.get("session_first_ms")))
        isolated_lines.append("| " + " | ".join(isolated) + " |")
        session_lines.append("| " + " | ".join(long) + " |")
    outcomes = {}
    for engine, variant in CONFIGS:
        group = [record for record in records if (record["engine"], record["variant"]) == (engine, variant)]
        outcomes[engine + "/" + variant] = dict(Counter(record["outcome"] for record in group))
    statuses = "\n".join("| " + key + " | " + str(sum(value.values())) + " | " +
                         "; ".join(f"{name}: {count}" for name, count in value.items()) + " |"
                         for key, value in outcomes.items())
    failed = Counter(record["engine"] + "/" + record["variant"] + "/" + record["id"] + ": " + record["outcome"]
                     for record in records if record["outcome"] != "executed")
    failures = "\n".join(f"- `{name}` — {count}." for name, count in failed.items()) or "Отказов исполнения нет."
    excluded = "\n".join(f"- `{name}` — {reason}" for name, reason in series["excluded_flat"].items())
    answers_bytes = sum(path.stat().st_size for path in (out / "answers").rglob("*.gz"))
    raw_bytes = sum(process["stdout_compaction"]["raw_bytes"] for process in processes)
    swap_observed = sum(bool(process.get("swap_observed")) for process in processes)
    profiles = dict(Counter(process.get("preload_profile", continuation.profile(process["engine"]))
                            for process in processes))
    amendment = collected.get("preload_amendment")
    preload_note = ""
    if amendment:
        shutil.copyfile(out / "preload-continuation-v2/policy.json", evidence / "preload-continuation.json")
        probe_path = out.parent / "preload-fix-probes/results.json"
        if probe_path.exists():
            shutil.copyfile(probe_path, evidence / "preload-fix-probes.json")
        preload_note = f"""
### Изменение предзагрузки по отдельному поручению пользователя

После **{amendment['completed_prefix']}** завершённых экземпляров серия
остановлена между процессами. По отдельному поручению пользователя
продолжены только ещё не начатые DuckDB flat: порции по 1 млн строк
сохранены, checkpoint теперь после {amendment['checkpoint_batches']} порций
и в конце таблицы, а не после каждой. Число checkpoint — 12 вместо 60.
База остаётся in-memory/COMPRESS; SQL, таймеры, 12 потоков, 20 млрд байт
и включённый swap не менялись.

Две отдельные пробы **только загрузки**, без тестовых SQL: 12 checkpoint —
80,262 с и VmHWM ≈17,13 ГБ; 6 checkpoint — 69,512 с и ≈20,53 ГБ.
Выбран первый вариант из-за меньшей памяти. Это по одной native-пробе,
не статистический performance-вывод и не ускорение SQL.

Сжатое представление и начальная память могут отличаться, хотя предзагрузка
вне SQL-таймера. Поэтому новая часть явно помечена профилем v2:
`{continuation.profile('duckdb', amendment['checkpoint_batches'])}`.
В attempts/summary/long_session сохранены `preload_profile` по фазам.
В частности, отдельные SSB flat выполнены до паузы, их длинная сессия —
после неё: разницу нельзя приписывать только повторному использованию кешей.

Прежние времена/входы/metadata не переписывались; SHA-256 всех 832 файлов
первого префикса проверены до и после продолжения, payload ответов не читался.
Исходный series.json сохранён, изменённые hashes двух исходников и новый
helper разрешены только явным
[continuation-policy](evidence/preload-continuation.json).
Пробы: [preload-fix-probes.json](evidence/preload-fix-probes.json).
"""
    independent = dict(Counter(record.get("independent_correctness", "not-independently-checked") for record in records))
    revision = run.ROOT / "source-revision.txt"
    source_revision = revision.read_text().strip() if revision.exists() else subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=run.ROOT, text=True).strip()
    baseline = dict(
        source_revision=source_revision, root=str(out), prepared_utc=series["prepared_utc"],
        completed=collected, evidence_published_utc=run.stamp(),
        threads=series["threads"], query_memory_limit_bytes=series["memory_bytes"],
        visible_wsl_memory_bytes=series["wsl_memory_bytes"], performance_final=False, swap_enabled=True,
        processes_with_swap_observation=swap_observed,
        preload_profile_instances=profiles, preload_amendment=amendment,
        profiles=series["resident_profiles"], timing=series["timing"], watchdog=series["watchdog"],
        scope=dict(engines=["clickhouse", "duckdb"], star_statements=66, flat_statements=60,
                   instances=256, attempts=1260, isolated_executions_per_query=4, long_sessions_per_config=1),
        outcomes=outcomes, independent=independent, ssb=summary["ssb"],
        comparisons=summary["comparisons"], full_answers=summary["full_answers"],
        result_validation=dict(status="skipped-user-request", policy=policy,
                               prior_results_are_not_new_validation=True),
        storage_bytes=dict(one_full_answer_per_form_gzip=answers_bytes, temporary_output_bytes_processed=raw_bytes,
                           retained_duplicate_stdout_bytes=0),
        answers=str(out / "answers"), float_rel_tol=1e-11, float_abs_tol=1e-7,
        protected_sha256=series["protected_sha256"],
        limitation="Diagnostic native timings after full preload; repeat result validation waived by user; swap retained; not a final performance baseline.")
    run.write(evidence / "baseline.json", baseline)
    report = f"""# ClickHouse и DuckDB: SF10, предзагрузка, времена и статусы

## 1. Статус и границы

По поручению пользователя от 2026-12-10 закрыты **{summary['attempts']} запланированных попыток**
в **{collected['instances']} экземплярах**: ClickHouse/DuckDB, star/flat.
Это **проверочная серия, не итоговый performance baseline**. Swap оставлен
включённым по последующему уточнению пользователя.
Сбор завершён: `{collected['finished_utc']}`.
**Повторная сверка ответов отменена пользователем для этой серии.**
Прежняя проверка не объявляется проверкой новых выдач.

Сейчас → после: новый процесс с ленивым чтением исходной базы внутри SQL →
полная копия выбранного набора в памяти БД **до первого тестового SQL**.
База загружается заново в каждом отдельном экземпляре и длинной сессии.
Ни один измеряемый запрос заранее не выполняется и не готовится.
Crystal/HeavyDB, движок проекта, compiler/runtime, overlap/replay не менялись.
Commit/push не выполнялись.

Прежние сравнительные данные целиком удалены **до** новой серии по явному
поручению пользователя; подготовленные SF10-базы и опыт Crystal сохранены.
Фактическая очистка — [cleanup.json](evidence/cleanup.json).
Старые времена не пересчитывались и не выдаются за новую методику.

- [Все cold/hot1/hot2/hot3, разброс hot и статусы](evidence/summary.csv).
- [Длинная сессия отдельно, все 252 выражения](evidence/long_session.csv).
- [Все попытки и исходные native times](evidence/attempts.csv).
- [Отмена повторной сверки](evidence/validation-policy.json).
- [Конфигурация, хеши и пути](evidence/baseline.json).

{history_note}

## 2. Окружение и конфигурация

WSL2 Ubuntu-26.04, AMD Ryzen 5 3600, 6 ядер/12 логических CPU.
ClickHouse server/client **26.5.1.474**, DuckDB CLI **1.5.3**.
Задано **{series['threads']} потоков, {series['memory_bytes']:,} байт**:
у ClickHouse это query tracker; у DuckDB — memory_limit, включающий базовые
in-memory данные. Границы tracker различаются, это не одинаковая аппаратная
квота. Server cap ClickHouse — {series['memory_bytes'] + 3_000_000_000:,} байт.
WSL MemTotal — {series['wsl_memory_bytes']:,} байт; swap — 4 ГиБ, включён.

| Конфигурация | Полная предзагрузка до SQL | Отличие от дискового профиля |
|---|---|---|
| ClickHouse star | Пять таблиц `Memory SETTINGS compress=1`, все колонки/строки | Нет MergeTree-индексов и чтения исходных parts в запросе |
| ClickHouse flat | Вся таблица из 58 колонок, тот же Memory-профиль | Иная физическая конфигурация, не прежний MergeTree |
| DuckDB star/flat | `COMPRESS`, копия schema, порционные `INSERT`, `FORCE CHECKPOINT`, `DETACH source` | Исходный дисковый каталог отсоединён до SQL |

Штатное сжатое представление декодируется при SQL; декодирование не вычитается.
DuckDB spill отключён (`max_temp_directory_size='0B'`), но **это не отключает
swap ОС**. Настройки внешней сортировки/агрегации и JOIN ClickHouse сохранены
в effective-командах. Кеш ответов ClickHouse выключен.
Полный набор, типы, metadata и readiness — `preload*`, `resident-*` каждого
экземпляра; конфиги/версии/исходники и hashes — `inventory/`, `series.json`.
Изменения защищённых входов: `{collected['input_mismatches']}`.
Для продолжения учитывается отдельно записанная поправка исходников
сборщика; dataset, SQL, бинарники и прежний префикс не изменялись.
{preload_note}

Native Text SF10: LINEORDER **59 986 217**, CUSTOMER **300 000**,
SUPPLIER **20 000**, PART **800 000**, DDATE **2557**.
Star — пять таблиц/58 колонок; flat — 59 986 217 строк ×58 колонок.
Категории строковые, даты YYYYMMDD и деньги — исходные целые.
Стандартный SSB не содержит NULL; это не замена synthetic nullable fixture.

## 3. Методика

[METHODOLOGY.md](../../olap_bench/METHODOLOGY.md).
Строго последовательно: **ClickHouse star → ClickHouse flat → DuckDB star →
DuckDB flat**. Следующий экземпляр стартует после остановки предыдущего и
обработки его выдачи. Есть эксклюзивный lock и проверка отсутствия других БД.

Star: 66 SQL ×(cold +hot1 +hot2 +hot3), затем одна сессия из 66 SQL.
Flat: 60 ×4, затем одна сессия из 60 SQL.
В обеих сначала 13 SSB в порядке manifest. Нет пятого SQL для выгрузки,
дополнительных warmup, PREPARE, EXPLAIN ANALYZE, FORMAT Null или добавленного LIMIT.
Настройка, полное копирование исходных таблиц и проверка metadata не входят
в таймеры SQL и не считаются дополнительным выполнением тестовых запросов.

| Показатель | Источник и границы |
|---|---|
| ClickHouse первый SQL / hot | `clickhouse-client --time`, native секунды ×1000; эта версия предпочитает server elapsed |
| DuckDB первый SQL / hot | `.timer on`, native `Run Time (s): real` ×1000, включая получение, форматирование и вывод |
| **summary SQL→полный CPU-ответ без печати** | Сопоставимый прямой замер отсутствует; native время не объявляется таким summary |
| Запуск/предзагрузка | Вне native SQL times; Bash time полного клиента хранится отдельно |

Округление CLI — 1 мс; `0.000` не означает бесплатный запрос.
Один cold и три hot — описательные значения, не распределение cold и не
доказательство устойчивого ускорения. Предполагаемый overhead не вычитается.
Timeout: {series['watchdog']}
Ошибки не заменяются; повтор после ошибки не считается подтверждённым hot.
В этой версии DuckDB SIGINT может завершить batch-клиент целиком: хвост
такого экземпляра остаётся `not-executed`, не запускается в новой сессии.

В **{swap_observed}** экземплярах изменились общесистемные swap-счётчики
между подготовкой и концом запроса. Это наблюдение охватывает и предзагрузку:
оно не доказывает, что конкретный SQL читал swap. Полная физическая
резидентность RAM и итоговые SLA не заявляются.

Выдача всех исполнений одинаково полная и пишется в обычный файл.
**После остановки экземпляра**, до следующего, сохраняются один полный ответ,
сырые native-строки времени, ошибки, row counts и SHA-256 всех попыток.
Gzip выбранного ответа проверяется обратным чтением; лишь затем временный
журнал с дубликатами удаляется. Во время SQL нет компрессора, сортировки или oracle.
Итого обработано {raw_bytes / 1024**3:.2f} ГиБ временной выдачи, но дубли
не накапливаются; ответы занимают **{answers_bytes / 1024**3:.2f} ГиБ**.

Правки диалекта/flat заморожены в `sql/` и `series.json`.
Flat сохраняет фильтры, проекции и исходный SQL LIMIT. Исключения:

{excluded}

## 4. Результаты

Ниже — **мс штатных таймеров**, не итоговое сравнение RAM latency или общий
CPU-ready summary. Cold — первый SQL после предзагрузки; hot — медиана трёх
успешных повторов в том же экземпляре/соединении.

### 4.1. Отдельный первый SQL и hot: SSB

| SQL | CH star cold | hot | CH flat cold | hot | Duck star cold | hot | Duck flat cold | hot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(isolated_lines)}

### 4.2. Длинные сессии: SSB

Только Q1.1 — первый тестовый SQL нового процесса. Остальные — первые
обращения после предыдущих SQL, не отдельные cold и не три hot-повтора.
Полная таблица остальных выражений: [long_session.csv](evidence/long_session.csv).

| Позиция | SQL | CH star | CH flat | DuckDB star | DuckDB flat |
|---|---|---:|---:|---:|---:|
{chr(10).join(session_lines)}

### 4.3. Все статусы

| Конфигурация | Попыток | Статусы |
|---|---:|---|
{statuses}

{failures}

{status_note}

Сырые времена и статусы хранятся независимо от наличия полного ответа.
Пустые времена отказов не заменяются нулём.
Команды, SQL, stderr, query_log, `records.json`, readiness и сведения об
удалении дубликатов: `{out}/clickhouse/`, `{out}/duckdb/`.

## 5. Корректность

Сохранено **{summary['full_answers']} полных выдач**, по одной на
выражение/конфигурацию, с headers, всеми строками, типами, row count и SHA-256.
Полный CSV/TSV в gzip — не окно первых строк и не одна контрольная сумма.

Пользователь отменил повторную сверку: «Убери сверку, она не нужна,
мы уже подтвердили результаты в тот раз».
Решение относится только к нынешней серии:
[validation-policy.json](evidence/validation-policy.json).

**Новые ответы не сравнивались** с CPU-oracle, между движками или между
star/flat. Не запускались повторный SSB oracle, numeric/Boolean/Top-100
проверки, нормализация больших ответов, их сортировка или `cmp`.
Полные выдачи не перечитывались финализатором: он использует только
готовые `records.json`/`process.json` и их штатные времена/ошибки.
Подтверждение режима — [validation-skipped.json](evidence/validation-skipped.json).

Статус проверки в CSV — **`skipped-user-request`**, не `oracle-pass`.
Число успешных исполнений не является числом заново подтверждённых ответов.
Прежняя проверка относится к прежней серии и не переносится автоматически
на нынешний профиль с предзагрузкой. Проверка целостности gzip при сохранении
остаётся защитой файлов, а не проверкой SQL-результата.

## 6. Выводы и решения

Исправлена граница первого запроса: исходные данные полностью скопированы
до SQL; запуск БД и первичная загрузка не спрятаны в cold.
Методика не прогревает готовый ответ/план тестового SQL.
Swap оставлен включённым; серия показывает времена и статусы после предзагрузки,
**не закрывает performance-приёмку**. Физические движки, память и границы
native CLI timers различаются; их числа нельзя приписать одному алгоритму.
Сверка ответов исключена по последующему явному поручению пользователя.

## 7. Воспроизведение и оставшаяся работа

Сборщик `run.py`; предзагрузка `resident.py`; проверка вместимости
`probe_resident.py`; короткий экспорт metadata — `timing_only.py`,
отчёт — `export.py`. Полная сверка из `analyze.py`/`validate.py` не запускается;
entry point старой очереди также учитывает waiver и сразу переходит к metadata.
Native guard `watchdog.sh` — только deadline,
не измеритель latency. Все тесты — `test_*.py`.

Артефакты: `{out}`. В репозитории только компактные evidence;
большие ответы остаются в WSL, дубли повторов удалены после каждого экземпляра.
Сборщик отказывается повторять уже начатые SQL. Новая серия требует
отдельного согласования; она не запускается автоматически этим отчётом.
Для воспроизведения нужны локальные пути исходных БД, прежний private
client config (пароль не публикуется), preflight inventory и те же бинарники.
Итоговые performance-условия с пользователем здесь не согласовывались.
"""
    (publish / "REPORT.md").write_text(report)
    print(json.dumps({key: value for key, value in summary.items() if key != "table"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
