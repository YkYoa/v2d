#!/usr/bin/env bash
cd /home/hoangpham/v2d
until grep -q REPOST_ALL_DONE outputs/track3/repost_all.log 2>/dev/null && grep -q NMVAL_DONE outputs/track3/nm_val7.log 2>/dev/null; do sleep 60; done
rm -rf outputs/track3/ep21/fp/water_pitcher/poses
bash track3/nm_val.sh 11 21 41 44 40 12 31
