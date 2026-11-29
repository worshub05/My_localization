Offline benchmark: 20 missions per row (orders R0-S2, R1-S3, R2-S1, R2-N4; route 60 m, 6 stops).

| Navigation pose | Missions completed | Stops reached | Mean stop error (m) | Max stop error (m) | PF localization RMSE (m) | Mean mission time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Particle filter | 20/20 | 120/120 | 0.044 | 0.069 | 0.027 | 234 |
| Odometry only | 0/20 | 66/120 | 0.432 | 1.126 | 0.026 | n/a |
| True pose (upper bound) | 20/20 | 120/120 | 0.019 | 0.020 | 0.027 | 236 |
