---
title: HQL Query Language
date: 2024-04-22
---
## Basic queries
HQL queries start with the FIND keyword followed by a collection name and an optional WHERE clause.

## Joins
A single query can join at most 3 collections. Larger joins must be split into multiple queries.

## Limits
Results are capped at 10,000 rows unless a LIMIT clause sets a different value.
