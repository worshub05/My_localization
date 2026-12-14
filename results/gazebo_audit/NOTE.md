# Status of these results

- `quick` audit (6 slots, particle filter): 6/6 discrepancies, 0 false alarms, clean run.
- `full_pf` and `full_odom` (24 slots): UNVERIFIED. Gazebo or nodes from earlier runs may
  have been still running and publishing, which corrupts poses. Re-run with
  `scripts/run_audit.sh`, which kills leftovers and refuses to start if any remain.
- Three-stop re-check (clean start): 5 of 6 labels read. `R1-N4-L1` returned no QR although
  the arm reached its target (frame contrast 36); to be investigated.
