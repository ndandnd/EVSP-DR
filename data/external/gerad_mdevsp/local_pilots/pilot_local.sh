#!/bin/bash
# usage: pilot.sh <converted-name> <out-name>
W=$(cd "$(dirname "$0")/../../../.." && pwd)
SP=${OUT_ROOT:-/tmp/gerad_pilots}; mkdir -p $SP
C=$W/data/external/gerad_mdevsp/converted/$1
rm -rf $SP/$2
cd $W/src && python3 run_capacity_terminal_cg.py --data-dir $C --csv trips.csv \
  --prices $C/prices_gerad_flat.csv --out $SP/$2 --cg-seconds 1200 --mip-seconds 300 --dive-seconds 600 \
  --target 0 --fleet-cap 60 --charge-kw 92.382 --battery-kwh 100 --max-trip2trip-min 45 \
  --plugs "$(cat $C/plugs.json)" > $SP/$2.log 2>&1
echo exit $?
python3 gerad_mdevsp.py audit $C $SP/$2 --max-trip2trip-min 45 >> $SP/$2.log 2>&1
test -f $SP/$2/dive_selected_routes.json && python3 gerad_mdevsp.py audit $C $SP/$2 --routes dive_selected_routes.json --max-trip2trip-min 45 >> $SP/$2.log 2>&1
echo done
