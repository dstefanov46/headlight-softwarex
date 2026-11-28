#!/usr/bin/env bash
# Exercise the entry point, including the unmodified legacy contract.
set -euo pipefail
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
temporary=$(mktemp -d)
trap 'rm -rf -- "$temporary"' EXIT
mkdir "$temporary/bin"
cat > "$temporary/bin/kubectl" <<'SH'
#!/usr/bin/env bash
echo fake-kubectl-ok
SH
cat > "$temporary/bin/curl" <<'SH'
#!/usr/bin/env bash
case "$*" in
  *api/v1/query*) echo '{"status":"success","data":{"result":[{"value":[0,"18"]}]}}' ;;
  *) echo 'Prometheus is Ready.' ;;
esac
SH
cat > "$temporary/bin/capture-python" <<'SH'
#!/usr/bin/env bash
[[ $(basename "$1") == preflight_capture.py ]] || exit 90
shift
printf '%s\n' "$@" > "$CAPTURE_ARGUMENTS"
exit 23
SH
# Git Bash Windows installations may expose python.exe without python3.exe.
if ! python3 -c 'import sys' >/dev/null 2>&1; then
  cat > "$temporary/bin/python3" <<'SH'
#!/usr/bin/env bash
exec python "$@"
SH
fi
chmod +x "$temporary/bin/"*
export PATH="$temporary/bin:$PATH"
export HEADLIGHT_PREFLIGHT_PROMETHEUS_URL=http://fixture-prometheus
export HEADLIGHT_PREFLIGHT_ARTIFACT_DIR="$temporary/legacy"
bash "$repo_root/experiments/scripts/preflight_headlight_v2_vm.sh"
report=("$temporary/legacy/"preflight-*.log)
[[ ${#report[@]} == 1 ]]
grep -q PREFLIGHT_OK "${report[0]}"
sha256sum -c "${report[0]}.sha256"

export HEADLIGHT_PREFLIGHT_PYTHON="$temporary/bin/capture-python"
export CAPTURE_ARGUMENTS="$temporary/arguments"
set +e
bash "$repo_root/experiments/scripts/preflight_headlight_v2_vm.sh" --capture --config 'config with spaces.json' --output 'output with spaces'
status=$?
set -e
[[ $status == 23 ]]
printf '%s\n' --capture --config 'config with spaces.json' --output 'output with spaces' > "$temporary/expected"
cmp "$temporary/expected" "$CAPTURE_ARGUMENTS"
echo PREFLIGHT_SHELL_REGRESSION_OK
