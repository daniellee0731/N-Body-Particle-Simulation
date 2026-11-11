# Checked trajectory recordings

These generated trajectories were produced by the current `nbody_simulate` executable with 60 seconds of playback at 30 FPS. Each has 1,800 frames (initial positions plus 1,799 integration steps) and was checked as version 3 with the listed particle/frame counts. OpenMP runs used 4 threads. The small two-body case is also included from sequential CPU.

| File | Scenario | Backend | Particles | Frames | Approx. size |
|---|---|---|---:|---:|---:|
| `two_body-openmp.nbody` | Two-body binary | OpenMP | 2 | 1,800 | 43 KB |
| `two_body-sequential.nbody` | Two-body binary | Sequential | 2 | 1,800 | 43 KB |
| `plummer-openmp.nbody` | Plummer cluster | OpenMP | 2,048 | 1,800 | 42 MiB |
| `collapse-openmp.nbody` | Cold collapse | OpenMP | 2,048 | 1,800 | 42 MiB |
| `disk-openmp.nbody` | Rotating disk | OpenMP | 4,096 | 1,800 | 85 MiB |
| `encounter-openmp.nbody` | Galaxy encounter | OpenMP | 4,096 | 1,800 | 85 MiB |

Replay a file from the repository root, for example:

```bash
./build/nbody_viewer --playback experiments/recordings/encounter-openmp.nbody
```

To create a new run, pass a new output filename because the writer refuses to overwrite existing trajectories. See the root README for the five-scenario recording loop and backend commands. Binary trajectory files are ignored by Git; this README stays in the repository as the manifest.
