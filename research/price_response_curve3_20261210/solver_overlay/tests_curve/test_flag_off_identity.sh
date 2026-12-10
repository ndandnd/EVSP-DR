#!/bin/bash
# Flag-off identity: the same constant-power probes under the girowin source and the curve source must print
# byte-identical JSON.  Network-free probe + toy 4-trip graph probe.  Usage: bash tests_curve/test_flag_off_identity.sh
set -u
PY=/home/nc437/evsp_env/bin/python
BASE=/home/nc437/ladder-lite/price_response_20261201
OLD=$BASE/solver_src_girowin_20261210
NEW=$BASE/solver_src_curve_20261210
T=$NEW/tests_curve
rc=0
for probe in "flag_off_probe.py" "test_toy_graph.py probe"; do
  a=$(cd /tmp && PYTHONPATH=$OLD $PY -B $T/$probe | sha256sum)
  b=$(cd /tmp && PYTHONPATH=$NEW $PY -B $T/$probe | sha256sum)
  if [ "$a" = "$b" ] && [ "${a%% *}" != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" ]; then
    echo "PASS flag-off identical: $probe ${a%% *}"
  else
    echo "FAIL flag-off differs: $probe old ${a%% *} new ${b%% *}"; rc=1
  fi
done
exit $rc
