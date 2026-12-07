ROOT="$PWD"
mkdir -p "$ROOT/build"
if [ -e "$ROOT/deps" ] || [ -L "$ROOT/deps" ]; then
  echo 'deps/ уже существует: проверьте файлы, не перезаписывайте каталог.'
else
  DEPS_WORK=$(mktemp -d "$ROOT/build/deps-XXXXXXXX")
  (cd "$DEPS_WORK" && bash "$ROOT/install-deps.sh") &&
    cp -a "$DEPS_WORK/deps" "$ROOT/deps"
fi
