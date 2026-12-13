---
title: Upgrading from 2.x to 3.x
date: 2024-04-22
---
## Upgrade path
Clusters must be upgraded to version 2.9 before moving to 3.x. Skipping 2.9 is not supported.

## Downtime
The upgrade requires a full cluster restart, so plan a maintenance window of about 30 minutes.

## Port change
Clients must be reconfigured after the upgrade because the default port changes from 7400 to 7410.
