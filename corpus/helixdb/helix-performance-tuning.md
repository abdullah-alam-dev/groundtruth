---
title: Performance Tuning
date: 2024-08-19
---
## Compaction
Background compaction merges data files. The compaction_threads option defaults to 2 and can be raised on machines with many cores.

## Bloom filters
Bloom filters are enabled for every collection and reduce disk reads for missing keys.

## Hardware
For write-heavy workloads, place the write-ahead log on a separate NVMe drive.
