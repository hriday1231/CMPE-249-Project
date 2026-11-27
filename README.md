# CMPE 249 Project: Camera Occupancy in Space the Cameras Can't See

**Course:** CMPE 249, Intelligent Autonomous Systems, Fall 2026, Prof. Kaikai Liu  
**Team:** Hriday Ampavatina, Aditya Hegde, Pramod Yadav

We measure how well camera-based 3D occupancy models predict space that no camera sees. An occupancy
model splits the space around a car into small cubes (voxels) and labels each one as free or as a
class such as road, car or building. Real-world benchmarks such as Occ3D [1] build their labels from
accumulated LiDAR scans and score only the voxels a camera can see, so they say little about the
space behind cars, walls and trees. We use the CARLA part of UniOcc [2], where the labels come from
the simulator's own 3D meshes and cover every voxel. For each frame, we cast a ray from the camera
through every pixel and sort each voxel into one of three regions. A voxel is visible when a ray
reaches it, occluded when it's inside a camera's view but behind the first surface on every ray, and
unobserved when it's outside all four camera views. We then train two existing camera occupancy
designs on the same data and score them in each region, by how far behind the surface a voxel is,
and by distance from the car.

## Team and experiments

Each of us owns one experiment, and the two models share everything except the step that moves image
features into the 3D grid, which decides what a model can put behind a surface. Both use a ResNet-50
image encoder, the same bird's-eye-view network, the channel-to-height head from FlashOcc [6], and the
same training settings (24 epochs, batch 4, 512 by 512 images, seed 0). Both learn from plain
cross-entropy on every voxel of the grid, occluded ones included, because the labels are complete.

| Experiment | Owner | What it does | Code | Results |
|---|---|---|---|---|
| E1 Visibility regions and evaluation | Hriday Ampavatina | Labels every voxel as visible, occluded or unobserved, scores predictions per region, and runs a visible-only reference | `occvis/visibility.py`, `occvis/metrics.py`, `scripts/make_regions.py`, `scripts/evaluate.py`, `scripts/reference.py` | `results/regions`, `results/visible_oracle` |
| E2 Depth-based model | Aditya Hegde | Lift-Splat-Shoot view transform [4], as used by BEVDet [5] and FlashOcc [6] | `occvis/lift_lss.py` | `results/lss` |
| E3 Projection model | Pramod Yadav | Each voxel samples the image features it projects to, as in MonoScene [7] and Simple-BEV [8] | `occvis/lift_proj.py` | `results/proj` |
| Shared | All | Data loader, network, training, comparison tables and figures | `occvis/data.py`, `occvis/model.py`, `scripts/train.py`, `scripts/predict.py`, `scripts/compare.py`, `scripts/show_frame.py` | `results/tables.md`, `results/figures` |

## Data

UniOcc-CARLA at 2 Hz has 1,200 training frames from ten scenes (Town01, Town01_Opt, Town02, Town03,
Town04, Town04_Opt, Town06, Town10HD, Town10HD_Opt and Town15) and 360 validation frames from three
other scenes (Town05, Town05_Opt and Town07), so no validation town appears in training. Each frame
has four 800 by 800 cameras (front, left, right and back, each with a 110 degree field of view) and a
200 by 200 by 16 grid of 0.4 m voxels that covers 40 m around the car. The validation frames contain
five of the ten classes: car, vegetation, road, terrain and building. The labels line up with the
LiDAR points only when the grid starts 2.2 m below the LiDAR, which is the ego origin, and
`occvis/data.py` also converts UniOcc's camera poses (x forward, y left, z up) to OpenCV axes. We
picked UniOcc-CARLA over CarlaOcc [3] because its 2 Hz release is about 13 GB, while CarlaOcc is
1.15 TB.

## Regions and metrics

`occvis/visibility.py` casts one ray per pixel of every camera (2.56 million rays per frame) through
the labeled grid in 0.1 m steps. Every voxel a ray passes before or at its first occupied voxel is
visible. A voxel whose center projects inside a camera image but that no ray reaches is occluded.
For each occluded voxel, we record how far behind the first surface it is, in four bands (0 to 1, 1
to 3, 3 to 10 and over 10 m). A voxel outside all four images is unobserved. Our visible region agrees with UniOcc's
own camera mask on 83.5 percent of voxels. Most of the difference is voxels our full-resolution rays
reach and the dataset's mask leaves out, and 94 percent of those are more than 20 m away.

`occvis/metrics.py` counts every voxel by region, distance band, true class and predicted class.
From those counts, occupancy IoU, precision and recall treat every class except free as occupied.
Recall is the share of occupied voxels a model also predicts as occupied, and IoU divides the
correctly predicted occupied voxels by every voxel that is occupied in the labels, the prediction or
both. The mIoU averages the per-class IoU over the classes with at least 100 labeled voxels in that
region. We also report what share of a model's correctly predicted occupied voxels fall in each
region, which shows how much of its full-grid score comes from space the cameras see.

## Results so far

| Region | Share of voxels | Share of occupied voxels | Share of the region that is occupied |
|---|---|---|---|
| Visible | 54.6% | 30.9% | 4.6% |
| Occluded | 45.0% | 68.7% | 12.4% |
| Unobserved | 0.4% | 0.4% | 8.4% |

Over the 360 validation frames, the cameras see 30.9 percent of the occupied voxels. The four 110
degree cameras leave only 0.4 percent of the grid out of view, so nearly all unseen space is hidden
behind something. The share the cameras see falls with distance, from 73.3 percent of occupied
voxels within 10 m to 16.9 percent at 30 to 40 m. A reference that copies the labels wherever a
camera sees and predicts free everywhere else scores an occupancy IoU of 30.9 and an mIoU of 31.1 on
the full grid. That is perfect perception with no inference behind surfaces, so any model that scores
above 30.9 on the full grid must be predicting occupied voxels the cameras can't see. The model
results (E2 and E3) are in progress. `results/tables.md` has every table, and
`results/figures/example_frame.png` shows one validation frame.

## Reproduce

Training needs one CUDA GPU, and the other steps also run on a CPU, though the ray casting is slower
there. The commands below run the depth-based model, and replacing `lss` with `proj` runs the
projection model. `DATA`, `PRED` and `RUNS` are any local folders.

```bash
pip install -r requirements.txt
python scripts/download_data.py --root DATA --splits train val
python scripts/make_regions.py --root DATA --split val --stats results/regions/stats.json
python scripts/reference.py --root DATA --out PRED/visible_oracle
python scripts/evaluate.py --root DATA --pred PRED/visible_oracle --out results/visible_oracle
python scripts/train.py --root DATA --lifter lss --out RUNS/lss
python scripts/predict.py --root DATA --ckpt RUNS/lss/model.pt --out PRED/lss
python scripts/evaluate.py --root DATA --pred PRED/lss --out results/lss
python scripts/compare.py
python scripts/show_frame.py --root DATA --frame scene_Town05:60 --pred LSS=PRED/lss --out results/figures/example_frame.png
```

## The September proposal

Our proposal from September 8, on post-hoc operating points in occupancy benchmarks, is kept as
submitted in `docs/proposal`. Prof. Liu's feedback on September 17 suggested a more basic question,
how well occupancy models predict regions the sensors don't observe, tested in simulation where every
voxel has a label, and the project now follows that suggestion.

## References

1. X. Tian et al., "Occ3D: A Large-Scale 3D Occupancy Prediction Benchmark for Autonomous Driving," NeurIPS 2023, arXiv:2304.14365.
2. Y. Wang et al., "UniOcc: A Unified Benchmark for Occupancy Forecasting and Prediction in Autonomous Driving," ICCV 2025, arXiv:2503.24381.
3. Y. Feng et al., "An Instance-Centric Panoptic Occupancy Prediction Benchmark for Autonomous Driving," CVPR 2026, arXiv:2603.27238.
4. J. Philion and S. Fidler, "Lift, Splat, Shoot: Encoding Images From Arbitrary Camera Rigs by Implicitly Unprojecting to 3D," ECCV 2020, arXiv:2008.05711.
5. J. Huang et al., "BEVDet: High-performance Multi-camera 3D Object Detection in Bird-Eye-View," arXiv:2112.11790.
6. Z. Yu et al., "FlashOcc: Fast and Memory-Efficient Occupancy Prediction via Channel-to-Height Plugin," arXiv:2311.12058.
7. A.-Q. Cao and R. de Charette, "MonoScene: Monocular 3D Semantic Scene Completion," CVPR 2022, arXiv:2112.00726.
8. A. W. Harley et al., "Simple-BEV: What Really Matters for Multi-Sensor BEV Perception?," ICRA 2023, arXiv:2206.07959.
