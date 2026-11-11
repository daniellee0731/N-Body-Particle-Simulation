# Trajectory recordings

The `.nbody` files listed below are legacy recordings produced with earlier experiment settings. They are preserved unchanged and are not overwritten or regenerated automatically. The viewer remains backward compatible with their trajectory format.

| File | Scenario | Backend | Particles | Frames | Approx. size |
|---|---|---|---:|---:|---:|
| `two_body-openmp.nbody` | Two-body binary | OpenMP | 2 | 1,800 | 43 KB |
| `two_body-sequential.nbody` | Two-body binary | Sequential | 2 | 1,800 | 43 KB |
| `two-body-long.nbody` | Two-body binary | Sequential | 2 | 1,800 | 43 KB |
| `plummer-openmp.nbody` | Plummer cluster | OpenMP | 2,048 | 1,800 | 42 MiB |
| `plummer-long.nbody` | Plummer cluster | Sequential | 2,048 | 1,800 | 42 MiB |
| `collapse-openmp.nbody` | Cold collapse | OpenMP | 2,048 | 1,800 | 42 MiB |
| `collapse-long.nbody` | Cold collapse | Sequential | 2,048 | 1,800 | 42 MiB |
| `disk-openmp.nbody` | Rotating disk | OpenMP | 4,096 | 1,800 | 85 MiB |
| `disk-long.nbody` | Rotating disk | Sequential | 4,096 | 1,800 | 85 MiB |
| `encounter-openmp.nbody` | Galaxy encounter | OpenMP | 4,096 | 1,800 | 85 MiB |

Play a preserved recording from the repository root:

```bash
./build/nbody_viewer --playback experiments/recordings/encounter-openmp.nbody
```

New recordings use the current scenario JSON, the derived physics-step count, and exactly 1,800 frames spanning the initial and final states. Give each run a new output filename; the trajectory writer refuses to overwrite an existing file.
