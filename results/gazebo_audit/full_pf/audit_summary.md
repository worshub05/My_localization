# Shelf audit report

- Labels scanned: 48
- Labels read correctly: 40 of 45 present
- Discrepancies found: 6 of 6 in scope
- False alarms: 5
- Duration: 394 s (simulated), navigating on pf

| Label | Expected | Read | Verdict |
|---|---|---|---|
| R0-S3-L1 | SKU-1028 | - | NO_LABEL |
| R0-S3-L2 | SKU-1035 | - | NO_LABEL |
| R0-S4-L2 | SKU-1049 | - | NO_LABEL |
| R1-S3-L2 | SKU-1147 | SKU-0815 | WRONG_ITEM |
| R0-N2-L1 | SKU-1070 | SKU-4711 | WRONG_ITEM |
| R1-S2-L1 | SKU-1126 | - | NO_LABEL |
| R1-S2-L2 | SKU-1133 | - | NO_LABEL |
| R1-N1-L2 | SKU-1175 | - | NO_LABEL |
| R2-S2-L1 | SKU-1238 | - | NO_LABEL |
| R1-N4-L1 | SKU-1210 | - | NO_LABEL |
| R2-N4-L1 | SKU-1322 | SKU-2468 | WRONG_ITEM |
