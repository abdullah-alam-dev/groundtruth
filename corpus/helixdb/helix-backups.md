---
title: Backups and Snapshots
date: 2024-05-30
---
## Taking snapshots
Snapshots are created with the helix snapshot command. After the first full snapshot, later snapshots are incremental.

## Retention
Snapshots are kept for 14 days by default. The retention period is set with the snapshot_retention_days option.

## Restoring
A snapshot is restored with helix restore --from followed by the snapshot path. The server must be stopped during a restore.
