#!/usr/bin/env bash
# Samples system memory and the test process footprint while the suite runs
# killed mid-suite still leaves a readable trace. Takes the sample interval in seconds.
set -u

interval="${1:-15}"

printf 'MON %-8s %12s %12s %12s %11s %12s %11s\n' \
    time mem_avail_kB pytest_rss_kB pytest_peak_kB pytest_maps swap_free_kB root_avail_kB

while true; do
    mem_avail=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    swap_free=$(awk '/^SwapFree:/ {print $2}' /proc/meminfo)

    # heaviest process whose command line mentions pytest, ignoring this monitor
    read -r pid rss <<<"$(ps -eo pid=,rss=,args= |
        awk '/pytest/ && !/resource_monitor/ {if ($2 > max) {max = $2; out = $1 " " $2}} END {print out}')"

    if [ -n "${pid:-}" ] && [ -r "/proc/${pid}/maps" ]; then
        maps=$(wc -l < "/proc/${pid}/maps")
        # catches a spike that peaks between two samples
        peak=$(awk '/^VmHWM:/ {print $2}' "/proc/${pid}/status")
    else
        rss="${rss:--1}"
        maps=-1
        peak=-1
    fi

    root_avail=$(df -k --output=avail / | tail -n 1 | tr -d ' ')

    printf 'MON %-8s %12s %12s %12s %11s %12s %11s\n' \
        "$(date -u +%H:%M:%S)" "$mem_avail" "${rss:--1}" "${peak:--1}" "$maps" "$swap_free" "$root_avail"
    sleep "$interval"
done
