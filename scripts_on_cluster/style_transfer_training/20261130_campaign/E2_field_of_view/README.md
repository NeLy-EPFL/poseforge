# Full-frame vs cropped timing experiment (2026-11-30)

Two paired CUT training runs that differ **only** in field of view, to measure
what full-frame training costs in wall-time and memory before committing to it.

| Arm | script | preprocess | what the model sees | pixel scale |
|-----|--------|-----------|---------------------|-------------|
| Full frame | `exp_fullframe_bs16.run` | `resize` to `NATIVE_SIZE` (no crop) | the whole 912×912 fly | native |
| Cropped control | `exp_cropped_control_bs16.run` | `crop` → RandomCrop(256), no resize | a 256 window | native |

Both use native pixel scale, so a leg is the same number of pixels wide in
each — "similar pixel content". The only difference is whole-frame vs 256
window (and the memory/time that follows). Everything else (ngf, netG,
lambda_GAN, lr, batch 16) is identical.

## ⚠️ Expect the full-frame arm to OOM at batch 16

Batch 16 "worked in the past" **at a 256 crop**. A full 912² frame is
`(912/256)² ≈ 12.7×` the activations of a 256 crop, so full-frame batch 16 is
~13× the activation memory of the run that fit — it will very likely OOM on an
80 GB H100. That is the point of the experiment: the monitor tells you the real
ceiling.

- Set `NATIVE_SIZE` in `exp_fullframe_bs16.run` to your dataset's true frame
  edge length (currently `912`). If it is wrong, `resize` silently rescales and
  the pixel scale no longer matches the control.
- To find the ceiling, lower `BATCH_SIZE` (16 → 8 → 4 → 2 → 1) and resubmit;
  read peak `gpu_mem_used_mb` from the monitor CSV each time.

## Reading the resource monitor

Each job writes `outputs/monitor_<jobid>.csv` (sampled every 5 s):

```
unix_ts,host_ram_used_gb,host_ram_total_gb,gpu_mem_used_mb,gpu_mem_total_mb,gpu_util_pct
```

- **GPU OOM** → the job dies and the last rows show `gpu_mem_used_mb` near
  `gpu_mem_total_mb`.
- **Host RAM blow-up** (dataloader workers) → `host_ram_used_gb` climbs toward
  `host_ram_total_gb`; lower `NUM_THREADS`.
- **Per-iteration time** is printed in the `.out` log every `PRINT_FREQ=50`
  iters (`optimize_time`); compare the two arms there.

## Scope

Short benchmark schedule (`N_EPOCHS=3`, no decay): enough to read steady-state
iter time and peak memory within one epoch. Raise `N_EPOCHS` only if you want a
full **quality** comparison rather than just timing/RAM.

## Submit

```bash
sbatch exp_cropped_control_bs16.run   # baseline: should fit, like exp1 did
sbatch exp_fullframe_bs16.run         # stress test: likely OOM at bs16
```
