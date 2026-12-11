#!/usr/bin/env bash
# Native per-statement safety guard, not a performance timer.
set -eu
action=$1
shift
case "$action" in
  arm)
    seconds=$1
    engine=$2
    token=$3
    test "$seconds" -gt 0
    test "$engine" -gt 1
    test ! -e "$token.pid"
    setsid bash -c 'sleep "$1"; printf "SIGINT\n" > "$3.fired"; kill -INT "$2"' \
      olap-query-deadline "$seconds" "$engine" "$token" </dev/null >/dev/null 2>&1 &
    printf '%s\n' "$!" > "$token.pid"
    ;;
  disarm)
    token=$1
    if test -f "$token.pid"; then
      read -r pid < "$token.pid"
      if test -r "/proc/$pid/cmdline" &&
          grep -Fq -- "$token" "/proc/$pid/cmdline"; then
        /bin/kill -TERM -- "-$pid" 2>/dev/null || true
      fi
    fi
    ;;
  *)
    exit 2
    ;;
esac
