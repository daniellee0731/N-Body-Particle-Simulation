# Example recordings

The committed example is `two_body-2-100000.nbody`. Play it from the repository root with:

```bash
./build-cpu/nbody_viewer --playback experiments/recordings/two_body-2-100000.nbody
```

Create a new two-body recording with:

```bash
./build-cpu/nbody_simulate --backend sequential \
  --config experiments/configs/two_body.json \
  --output experiments/recordings/two_body-example.nbody
```

The trajectory writer refuses to overwrite an existing file. Scenario presets and recording settings are in `experiments/configs/`.
