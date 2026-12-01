| original_op | theory_op | shape | hardware | op_type | theory_latency_us | flops (summary) | io (elements) |
|---|---|---|---|---|---:|---|---|
| te::rmsnorm_fwd | te::rmsnorm_fwd | `[[4096, 1, 1536], [1536]]` | GCU400 | 1D | 16.336188 | {"1D": [50331648], "SFU": [6291456]} | 12582912 |
| te::rmsnorm_fwd | te::rmsnorm_fwd | `[[4096, 1, 1536], [1536]]` | H100SXM | 1D | 11.390233 | {"1D": [50331648], "SFU": [6291456]} | 12582912 |
| te::rmsnorm_fwd | te::rmsnorm_fwd | `[[4096, 1, 1536], [1536]]` | H200SXM | 1D | 8.693038 | {"1D": [50331648], "SFU": [6291456]} | 12582912 |
| te::rmsnorm_fwd | te::rmsnorm_fwd | `[[4096, 1, 1536], [1536]]` | A100SXM40G | 1D | 22.295019 | {"1D": [50331648], "SFU": [6291456]} | 12582912 |
| te::rmsnorm_fwd | te::rmsnorm_fwd | `[[4096, 1, 1536], [1536]]` | H20SXM | 1D | 9.86432 | {"1D": [50331648], "SFU": [6291456]} | 12582912 |
| te::rmsnorm_fwd | te::rmsnorm_fwd | `[[4096, 1, 1536], [1536]]` | H800SXM | 1D | 11.390233 | {"1D": [50331648], "SFU": [6291456]} | 12582912 |
