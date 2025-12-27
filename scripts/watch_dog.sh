#!/bin/bash

LOGFILE="gpu_log.txt"

while true; do
    echo "==== $(date) ====" >> "$LOGFILE"
    nvidia-smi >> "$LOGFILE"
    echo "" >> "$LOGFILE"
    sleep 60
done

# nohup ./watch_dog.sh > gpu_monitor.out 2>&1 &