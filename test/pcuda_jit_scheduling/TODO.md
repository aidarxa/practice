# JIT scheduling: очередь сборки, память и перекрытие

## Разрешение пользователя — 2026-12-06

Работать в `pcuda`, без commit/push. Сначала очистить ненужное в `build/`.
Исправить работу `CRYSTAL_JIT_OVERLAP_EXPERIMENT=1` вместе с
`reuse_scratch_buffers=on`. Заменить группы сборки общей очередью с отдельной
готовностью модулей. По умолчанию четыре слота; конфигурация допускает не больше
доступного числа логических CPU. Включать overlap/reuse по умолчанию только
после проверки корректности, памяти и фактического выигрыша.

Это не разрешение R1, replay, новых SQL-возможностей, объединения ядер,
изменения ABI или внутреннего JIT AdaptiveCpp.

**Последующее решение 2026-12-07:** пользователь принял этот рабочий срез,
поручил привести репозиторий в порядок, выполнить commit и push в `pcuda`.
Прежний запрет относится к фазе опытов. Ограничения R1/E1/E2/replay,
этапа 8 и SQL SLA сохраняются.

## Точка продолжения

Сначала читать этот файл и раздел 1 [REPORT.md](REPORT.md), затем только
указанные там исходники. Не перечитывать все прежние отчёты без необходимости.
Артефакты этой работы: `build/pcuda-jit-scheduling/run-20261206-v1/`.
Продолжение: реализация и проверки корректности готовы. Release/CPU-only CTest
22/22 и 20/20; четыре проверки workspace проходят. `validation-v1`: 528 попыток,
512 правильных/16 ожидаемых memory-отказов; 140 parameter-ответов/4 hidden-SUM
отказа, Text 131/131, manual 26/26. `long-validation-v1`: 128 правильных/4
ожидаемых отказа в одном наблюдаемом CLI; все 66 удержаний вперёд/назад равны,
после ошибки только база. Quality 57 host-определений, 278/309 регионов,
CRAP max 9,584; мутации 12/12 и 9/9. Итоговое решение о default описано ниже.

**Разрешённая работа завершена.** Подготовлен `control-release`: та же очистка
workspace, но прежняя сборка группами. Во всех performance-вариантах выбирать
**один manifest/PCH из `release/pcuda-jit`**, не отдельный control PCH.
`control-maxslots-checks-v1/validation-v2.json`: 6 правильных ответов,
12 реально одновременных native jobs, исходники модулей побайтно равны.
У batch нет task timestamps, это не ноль работающих задач.

**Performance завершён.** `series-analysis-v4`: 252 процесса/2268 правильных
ответов, 2016 повторов без S1, 1560 Clang +1560 LLD traces; все 252 набора тел
модулей совпали с контролем после замены identity. Сравнение в REPORT 4.2–4.6.
Основная польза — overlap: Q2.1/Q4.2 быстрее во всех plain/traced парах;
очередь/reuse сами по себе общего speedup не показали. Default overlap=on;
reuse не менялся (местный конфиг false, builtin/example true).

**Заключительная проверка завершена.** `default-release/default-cpu`:
CTest 22/22 и 20/20; четыре workspace modes. Обычный `long-plain-v1`:
128 правильных/4 ожидаемых отказа, SSB 26/26, 64 возврата без S1.
Builtin/default, местный config и явный off — 9/9 ответов/3 возврата без S1;
ещё шесть GPU fixtures успешны. Общий dryer с workspace — 58 определений,
нет rank≥0,8; Python runner/analyzer 7/7, tools/ub 25/25.
Финальные hashes — `environment-final-v1.json`, measured inputs изменились
только в initializer `config.h` (`post-series-inputs-v1.json`).
Измеренные `release/control-release` не перезаписаны. Performance-процессов
не добавлять: default checks — корректность, не четвёртые измерения.
Дальнейшие R1/E1/E2, replay, новые очистки и SQL SLA требуют отдельного поручения.
Для передачи версии подготовлены `evidence/measurements.csv` (2268 записей)
и `evidence/baseline.json` (конфигурация, hashes, сводки, наблюдения процессов).
Это компактная копия готовых результатов, не новая серия и не полный payload.

## План и проверяемые условия

- [x] Уточнить границы: ускорение overlap/reuse возможно, но не гарантировано.
- [x] Инвентаризировать верхние каталоги `build/`; до очистки `du` около 23 GB.
- [x] Сохранить исходное состояние, команды/хеши, текущий контрольный executable
  и совместимый PCH. Не отменять уже имеющиеся незакоммиченные правки.
- [x] Очистить старые воспроизводимые `.o`/`.so`/executables и копии сборок;
  сохранить сырые измерения, traces, SQL/generated sources, команды и oracles.
  Проверенные одинаковые большие payload допускается хранить совместно с
  сохранением прежних путей и контрольных сумм. Записать `du` и фактический `df`.
  `cleanup-*.json/jsonl`: 90 118 binaries удалены, 192 выгрузки упакованы,
  1101 одинаковый архив объединён с сохранением путей/байтов.
  `du` 24 670 261 248→6 916 698 112 bytes; `df` +8 403 083 264 bytes.
  Контрольный db_cli SHA-256 `e2012ca61fd019103a4952c1d3c3c54d82a4dce5f310a6c840a15c71d0c41e9e`.
- [x] Получить красные проверки удержания памяти: успех → другой SQL,
  отказ → другой SQL, возврат к прежнему SQL, reuse/overlap off/on.
  Исходные switch/failure красные; конечные switch/failure/pressure/fetch зелёные.
- [x] Исправить только подтверждённое удержание освобождаемых query/service
  buffers. Не освобождать живой результат до fetch, не ослаблять guard,
  не вычитать реально занятую память из ledger.
- [x] Проверить границы `jit_jobs`: ноль, один, четыре, CPU limit,
  превышение limit; безопасное поведение при неизвестном числе CPU.
  Host queue/limit/native-readiness и config cases проходят.
  Limit сейчас `std::thread::hardware_concurrency()`,
  неизвестный count →1; default `min(4, limit)`.
- [x] Заменить batch barrier общей очередью до `jit_jobs` активных
  compile→link цепочек. Отдельная готовность каждой `.so`; процессные артефакты,
  счётчики и ошибки не должны конфликтовать.
- [x] Сохранить основной поток единственным владельцем cache/load/GPU;
  все binaries, включая неиспользованные ветки, проверять до atomic commit.
  Ошибки: late compile/ABI, GPU drain, join, повтор, отсутствие расхода typed slots.
- [x] CPU-only/Release CTest; поведенческие host/GPU проверки новых контрактов.
- [x] Все 66 current/current_heavy, 13 SQL/manual SSB, HAVING, Text/NULL/OR/MHT,
  параметры, возвраты к готовым планам и ожидаемые отказы двух wide форм без R1.
- [x] Дополнение пользователя: длинная непрерывная сессия одного `db_cli` —
  все 66 выражений в порядке manifest, затем сразу те же 66 в обратном порядке,
  без перезапуска и паузы на offline-анализ. Основной режим overlap=1/reuse=on.
  Проверять ответы, возвраты к готовым модулям, память между SQL и продолжение
  после ожидаемых отказов; не считать успешный выход процесса достаточным.
  Наблюдаемый CLI и обычный CLI финальной сборки прошли.
- [x] Общие `tools/ub/`: покрытие выбранного host-кода, CRAP <10,
  межфайловое сходство и направленные мутации в независимых копиях.
- [x] Сравнимые first +8 repeats: максимум 3 plain +3 traced процессов
  на условие, ротация вариантов, native timers, проверка ответов после серии.
  Разделить эффект очереди, overlap и reuse; показывать прямой summary,
  Generated execute, fetch, native compile/link, load и startup.
  План: 252 процесса/2268 результатов. Все 18 работающих форм batch/off/off
  против queue/on/on; на Q1.1/Q2.1/Q4.2 ещё queue/off/off и queue/on/off,
  чтобы разделить очередь, overlap и reuse. Одна PCH и одинаковый runtime.
- [x] По результатам решить о default-on. Не считать уменьшение отдельного
  поля ускорением, если выросло общее ожидание или расход памяти.
- [x] Обновить REPORT, `timing.md`, конфигурацию/руководство, `todo.md` и AGENTS
  фактическими решениями; не закрывать этап 8 или SQL SLA автоматически.

## Ограничения очистки и измерений

Прежние raw/traces не удалять. Не пересобирать старый эксперимент поверх
нового `src/` и не выдавать его за старый контроль. `/home/aidar/practice/`
строго только читать. Новые результаты не переписывают прежние отказы.
Не запускать одновременно performance и сборки/аналитику.

## Команды продолжения

```bash
R=build/pcuda-jit-scheduling/run-20261206-v1
python3 test/pcuda_jit_scheduling/run.py series --run "$R" --output "$R/series-new" --blocks 3 --timing-model pcuda-modules-v1
# Только после collection-complete.json:
python3 test/pcuda_jit_scheduling/analyze.py --source "$R/series-v1" --reference "$R/validation-v1/reference.json" --output "$R/analysis-new"
# В конце — настоящий db_cli, без allocation observer:
python3 test/pcuda_jit_scheduling/run.py long-plain --run "$R" --build "$R/default-release" --output "$R/long-plain-new" --timing-model pcuda-modules-v1
python3 test/pcuda_jit_scheduling/validate.py --run "$R" --source "$R/long-plain-new" --reference "$R/validation-v1/reference.json" --output "$R/long-plain-validation-new" --long
```

Для длительных фоновых tool-команд задавать timeout не менее 30 минут
(performance-серия дольше); background=true останавливает команду по timeout.
Первый correctness-сбор `checks-v1` прерван внешним лимитом 120 секунд;
три завершённых процесса повторно использованы через проверенные symlinks
в `checks-v2`, незавершённое не объявлено успехом. Остаточных GPU-процессов
после прерывания не было.
