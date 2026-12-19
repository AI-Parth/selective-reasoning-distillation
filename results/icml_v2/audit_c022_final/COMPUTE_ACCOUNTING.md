# Compute Accounting (C001–C022, Session-Hours & 2×T4 GPU-Hours)

All GPU compute used **only authorized private Kaggle free-tier 2× NVIDIA T4 sessions** (`0` paid compute, `0` local GPU usage).

| Account | Cycle | Completed / Failed Jobs | Session-Hours | 2×T4 GPU-Hours | Quota Status |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `parthasati` | E1–E16 + C001–C007 | Full E1–E16 suite, C003, C004, C005 (`4.63h`), E19 (`1.03h`), C006 s0 (`1.20h`) | `46.08h` | `92.16` | **Exhausted (`45.00h` weekly cap reached after C007)** |
| `pd0706` | C008–C012 | `E20 s1` (`1.26h`), `E20 s2` (`1.18h`), `E24 v1/v2` (`0.45h`), `E25 q17b v1/v2` (`1.56h`) | `4.45h` | `8.90` | Active |
| `pd0706` | C016–C020 | `E25 q17b s1` (`1.43h`), `E25 q17b s2` (`1.85h`), `E24 PCGrad` (`1.54h`), `E23 v1/v2` (`1.95h`) | `6.77h` | `13.54` | Active (~`11.22h` total used on `pd0706`) |
| `parthasati12` | C009–C012 | `E21 v1/v2` (`1.22h`), `E22 v1/v2` (`1.25h`), `E25 Llama s0` (`0.46h`) | `2.93h` | `5.86` | Active |
| `parthasati12` | C017–C021 | `E25 Llama ms` (`1.30h`), `E22 s1/s2` (`1.85h`), `E21 v1/v2` (`2.85h`), `C021` (`1.15h`), `E24 s1/s2` (`0.85h`) | `8.00h` | `16.00` | Active (~`10.93h` total used on `parthasati12`) |
| **Grand Total** | **All Cycles** | **100% of C001–C022 core & replication suite** | **`68.23h`** | **`136.46`** | **0 active GPU jobs** |

*Note: Exact remaining Kaggle weekly quota is not exposed via CLI; tracked session-hours above include failed/retried runs (`E21 v1` DNS, `E22 v1` DNS, `E24 v1` OOM, `E25 q17b v1` RAM OOM, `E23 v1` RAM OOM, `E21 s1s2 v1` CRLF bug) transparently.*
