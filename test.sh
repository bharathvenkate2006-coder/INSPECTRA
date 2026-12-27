#!/bin/sh
# Runs the test groups side by side.
cd "$(dirname "$0")" || exit 1
unset PYTHONPATH
pids=""
for t in scan checks thermal server anomaly edge trace training_data; do
  .venv/bin/python -m pytest -q -p no:cacheprovider -W ignore "tests/test_$t.py" & pids="$pids $!"
done
bad=0; for p in $pids; do wait "$p" || bad=1; done
exit $bad
