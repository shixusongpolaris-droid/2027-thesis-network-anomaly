# Lab extraction environment patch

## `cicflowmeter-0.1.6-tcp-flags.patch`

Upstream **cicflowmeter 0.1.6** implements `FlagCount.has_flag` as:

```python
for packet in packets:
    if flag[0] in str(packet.flags):
        return 1
```

On modern Scapy, `packet.flags` on an Ethernet/IP/TCP packet resolves to the
**IP header** flags (e.g. `DF`), not TCP flags. The observable effect is that
flows can report `FIN Flag Count=1`, `SYN Flag Count=0`, `ACK Flag Count=0`,
`Fwd PSH Flags=0` regardless of the actual TCP handshake.

The patch reads `packet["TCP"].flags` and skips non-TCP packets. It is applied
in the separate extraction environment `.venv-lab`; the main model environment
`.venv` uses `requirements.txt` and does not install cicflowmeter.

### Apply

From the repository root:

```bash
patch -d .venv-lab/lib/python3.9/site-packages -p1 < patches/cicflowmeter-0.1.6-tcp-flags.patch
```

`requirements-lab.txt` pins the complete Python 3.9 extraction environment.
The installed patched file is the same as upstream 0.1.6 plus this patch
(verified by applying the patch to an extracted upstream wheel and diffing).

### Fixed authorized sample

- Fixture: `lab/fixtures/cicflowmeter_patch/sample.pcap` (synthetic, 7 packets,
  two lab IPs, explicit MACs, fixed timestamps; no real/sensitive traffic).
- Generator: `lab/make_cicflowmeter_patch_fixture.py` (run with `.venv-lab/bin/python`).
- Golden output: `lab/fixtures/cicflowmeter_patch/expected.json` (all 82 columns).
- Test: `lab/check_cicflowmeter_patch.py` extracts the sample with
  `.venv-lab/bin/cicflowmeter` and compares every output column to the golden
  row, checks the installed source has the TCP fix and lacks the old IP-flag
  pattern, and records hashes of the fixture/patch/requirements.

The crafted sequence is client SYN, server SYN-ACK, client ACK, client
PSH-ACK + payload, server ACK, client FIN-ACK, server FIN-ACK. The patched
output must show:

| Field | Expected | Upstream-bug signature |
|---|---:|---:|
| `syn_flag_cnt` | 1 | 0 |
| `ack_flag_cnt` | 1 | 0 |
| `fin_flag_cnt` | 1 | 1 (from IP `DF`) |
| `fwd_psh_flags` | 1 | 0 |
| `bwd_psh_flags` | 0 | 0 |
| `fwd_urg_flags` / `bwd_urg_flags` | 0 / 0 | 0 / 0 |
| `tot_fwd_pkts` / `tot_bwd_pkts` | 4 / 3 | 4 / 3 |

(Note: `FlagCount.has_flag` returns a presence bit per direction, not a packet
count; that is upstream behavior and is preserved by the patch.)

### Reproduce

```bash
.venv-lab/bin/python -B lab/make_cicflowmeter_patch_fixture.py \
  --out-dir lab/fixtures/cicflowmeter_patch
.venv/bin/python -B lab/check_cicflowmeter_patch.py \
  --out results/p0_3_extraction_env/<run_id>/report.json
```

### Provenance observed on 2026-12-29

- Upstream wheel used for the diff: `cicflowmeter-0.1.6-py3-none-any.whl`
  (SHA-256 `9e4b356e8a1b93932365d9de83b74938562bf4323e7e014a6eacc17643fb630a`; it is not vendored).
- Patch file SHA-256: `a20dd164631e90fe7762ad4efc857b4b71ac8c6ec7d0c4bd61b3e6e80ef597f3`.
- Fixture pcap SHA-256: `4715165d2ff059238fd1aba4cffbe9a050889734eda806d87fb69738cab0401a`.
- Expected JSON SHA-256: `108ae5158a8d9cbb20b8ff3c3d8b15bcd351c122b24a0a169304ee538f60fec6`.
- The repository does **not** vendor the upstream wheel; only the patch and the
  fixed synthetic fixture are stored. Download `cicflowmeter==0.1.6` if you need
  to re-verify the diff.
