#!/usr/bin/env bash
# Samples system memory and the test process footprint while the suite runs
# killed mid-suite still leaves a readable trace. Takes the sample interval in seconds.
set -u

interval="${1:-15}"

printf '%-8s %12s %12s %11s %10s\n' time mem_avail_kB pytest_rss_kB pytest_maps swap_free_kB

while true; do
    mem_avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    swap_free=$(awk '/^SwapFree:/ {print $2}' /proc/meminfo)

    # heaviest process whose command line mentions pytest, ignoring this monitor
    read -r pid rss <<<"$(ps -eo pid=,rss=,args= |
        awk '/pytest/ && !/resource_monitor/ {if ($2 > max) {max = $2; out = $1 " " $2}} END {print out}')"

    if [ -n "${pid:-}" ] && [ -r "/proc/${pid}/maps" ]; then
        maps=$(wc -l < "/proc/${pid}/maps")
    else
        rss="${rss:--1}"
        maps=-1
    fi

    printf '%-8s %12s %12s %11s %10s\n' \
        "$(date -u +%H:%M:%S)" "$mem_avail" "${rss:--1}" "$maps" "$swap_free"
    sleep "$interval"
done
