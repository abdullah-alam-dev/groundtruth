---
title: Replication in HelixDB 2.x
date: 2022-03-10
---
## Topology
HelixDB 2.x uses asynchronous primary-replica replication. A cluster supports at most 5 replicas per primary.

## Failover
Failover is manual. An operator promotes a replica with the helix promote command.

## Consistency
Reads from replicas may be stale because replication is asynchronous.
