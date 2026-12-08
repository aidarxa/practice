# Воспроизведение SSB на другом GPU и масштабе данных

Все команды — **в Bash из корня репозитория**, не из `.bench/`.
`prepare_ssb.sh` сам собирает генератор, создаёт и импортирует SSB: отдельно
запускать dbgen не нужно. Строки остаются Text, без словарной замены числами.
Другой SF поддерживается; **произвольная схема другой БД этим скриптом не загружается**.
На другом GPU/SF повторяется методика, а не гарантируются прежние времена.
Сейчас → после: RX 5700 XT/SF10 → новая сборка на целевом GPU и выбранный SF.

## 1. Собрать движок на целевой машине

Нужны Linux, GPU-драйвер и совместимый AdaptiveCpp с PCUDA; `acpp`, совместимый
`clang++`, `ld.lld`, CMake ≥3.20, Make, Git и Python ≥3.10 должны быть доступны.
Старые бинарники, PCH и кеши компиляции с другой машины не переносите.

```bash
# Только в свежем клоне без deps/:
bash install-deps.sh

BUILD="$PWD/build/reproduce"
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=clang++ -DACPP_TARGETS=generic \
  -DCRYSTAL_PCUDA_COMPILER="$(command -v acpp)"
cmake --build "$BUILD" -j4
ctest --test-dir "$BUILD" --output-on-failure
```

Для другого SDK используйте новый `BUILD`. При несовместимых C++-заголовках
задайте одинаковый `--gcc-install-dir` в `CMAKE_CXX_FLAGS` и
`CRYSTAL_PCUDA_FLAGS`: [пример настройки](../docs/BUILD_AND_RUN.md#toolchain).
После обновления исходников снова выполните сборку — старый CLI сам не обновляется.

## 2. Подготовить или выбрать данные

```bash
SF=10                         # Например, 1, 10 или 20
DATA="$PWD/data/ssb/sf$SF"
bash bench/prepare_ssb.sh --scale "$SF" --output "$DATA"
```

Если подходящий `dataset.manifest` уже есть, пропустите генерацию: существующий
набор не перезаписывается. Если `.tbl` уже получены из dbgen, вместо генерации:

```bash
bash bench/prepare_ssb.sh --scale "$SF" --from-tbl /path/to/tables --output "$DATA"
```

Для повтора прежнего SF10 оставьте `SF=10`. SF1 потребляет меньше памяти,
но это уже другая нагрузка. При смене только SF пересборка движка не нужна.
Не отключайте защиту памяти ради большого SF; не все запросы помещаются на любой GPU.

## 3. Выбрать GPU и проверить ответы

Замените `A100` уникальной подстрокой имени своего GPU. Пример использует
перекрытие сборки и повторное использование буферов, по четыре слота сборки.
Если логических CPU меньше четырёх, уменьшите `jit_jobs`; `-j4` выше — другая настройка.
Пустое имя `CRYSTAL_DEVICE_NAME=""` выбирает первый GPU, если совпадений по имени несколько.

```bash
export LC_ALL=C CRYSTAL_DEVICE_NAME="A100" CRYSTAL_DATA_DIR="$DATA"
export CRYSTAL_PCUDA_MANIFEST="$BUILD/pcuda-jit/toolchain.manifest"
export CRYSTAL_JIT_OVERLAP_EXPERIMENT=on
export ACPP_ADAPTIVITY_LEVEL=1 ACPP_ALLOCATION_TRACKING=1
cat > "$BUILD/reproduce.conf" <<'EOF'
jit_jobs=4
reuse_scratch_buffers=on
memory_guard_enabled=on
memory_guard_reserve_fraction=0.10
memory_guard_reserve_bytes=512MiB
extended_timing=on
EOF
export CRYSTAL_CONFIG="$BUILD/reproduce.conf"
"$BUILD/db_cli" < test/queries/sql/q33.sql

mkdir -p /tmp/opencode
python3 test/ssb_native_data/validate.py --build "$BUILD" --data "$DATA" \
  --timing-model pcuda-modules-overlap-exp-v1
```

Ожидается `SQL 26/26; manual 13/13; success=True`: проверяются по два ответа
всех 13 SQL и ручных реализаций со свежим независимым CPU-эталоном.
Каталог проверки содержит `reference.json` и логи. Проверка создаёт свой конфиг;
её времена не являются независимой серией холодных запусков.
SQL Q1.1 включает `1994-01-01`, ручной вариант — только 1993 год; эталон учитывает оба.

## 4. Если нужны замеры: первый запуск и восемь повторов

Пример для Q4.2: три процесса без трассировки и три с Clang/LLD-трассировкой,
с чередованием порядка. Каждый процесс получает новый кеш AdaptiveCpp.
Не запускайте рядом сборки, другие GPU-задачи или анализ результатов.

```bash
QUERY=q42
TIMEFORMAT='wall_s=%6R user_s=%6U system_s=%6S'
for n in 1 2 3; do
  MODES=(off on); if [[ $n == 2 ]]; then MODES=(on off); fi
  for TRACES in "${MODES[@]}"; do
    RUN=$(mktemp -d "$BUILD/${QUERY}-${TRACES}-XXXXXXXX")
    mkdir "$RUN/appdb" "$RUN/modules" "$RUN/tmp"
    cp "$BUILD/reproduce.conf" "$RUN/crystal.conf"
    printf 'jit_traces=%s\njit_keep_artifacts=on\njit_artifact_dir=%s\n' \
      "$TRACES" "$RUN/modules" >> "$RUN/crystal.conf"
    {
      printf '%s\n' '\dump off' '\timing on' '\limit all'
      for i in {0..8}; do cat "test/queries/sql/$QUERY.sql"; printf '\n'; done
      printf '%s\n' '\q'
    } > "$RUN/input.sql"
    export CRYSTAL_CONFIG="$RUN/crystal.conf" ACPP_APPDB_DIR="$RUN/appdb" TMPDIR="$RUN/tmp"
    { time "$BUILD/pcuda_acceptance_first_result" "$RUN/first-result.json" "$BUILD/db_cli" \
        < "$RUN/input.sql" > "$RUN/stdout.log" 2> "$RUN/stderr.log"; } 2> "$RUN/process.time"
  done
done
```

Для остальных SSB заменяйте `QUERY` на имя файла из `test/queries/sql/`.
Сравнивайте первый **Total query time** и отдельно медиану восьми повторов;
показывайте медиану и разброс трёх процессов. Трассированные серии считайте отдельно.
У повторов должны быть нулевые `plan_codegen/module_codegen/compiler/linker/loads/symbols`.
После всей серии сверяйте ответы с `reference.json`: код выхода CLI сам по себе
не доказывает правильность, а проверка из шага 3 не проверяет эти новые логи автоматически.

Для режима без перекрытия задайте `CRYSTAL_JIT_OVERLAP_EXPERIMENT=off`;
у проверки из шага 3 также смените модель на `pcuda-modules-v1`.
Первый **Generated execute time** между режимами напрямую не сравнивайте:
при перекрытии он включает ожидание модулей, а не только исполнение готового кода.
Новый `appdb` не означает очищенный кеш ОС/драйвера; внутри восьми повторов кеш сохраняется.

Сохраните commit (`git rev-parse HEAD`), модель GPU/драйвер, версии AdaptiveCpp/Clang,
конфиг, хеши бинарника и `dataset.manifest`, все логи и трассы. Предыдущий рабочий
срез — `102a21f`; [результаты и границы](../test/pcuda_jit_scheduling/REPORT.md),
[определения времени](../timing.md). На другом устройстве результаты нужно проверить заново.
