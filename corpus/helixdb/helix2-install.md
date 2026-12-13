---
title: Installing HelixDB 2.x
date: 2022-03-10
---
## System requirements
HelixDB 2.x requires at least 4 GB of RAM and a 64-bit Linux kernel. SSD storage is recommended but not required.

## Default settings
After installation the server listens on port 7400 by default. Data files are stored in /var/lib/helix2.

## Starting the server
Start the service with systemctl start helix2. The first start creates an admin user whose password is printed to the log.
