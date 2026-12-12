# CMPE 249 Project: Camera Occupancy in Space the Cameras Can't See

**Course:** CMPE 249, Intelligent Autonomous Systems, Fall 2026, Prof. Kaikai Liu  
**Team:** Hriday Ampavatina (`hriday1231` on GitHub), Aditya Hegde (`AdityaHegde712`), Pramod Yadav (`sp1ffygeek`)  
**Video:** https://www.youtube.com/watch?v=-uOtlLvbMYQ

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
image encoder, the same bird's-eye-view network, the channel-to-height head from FlashOcc [6], and
the same training settings (24 epochs, batch 4, 512 by 512 images, seed 0). Both learn from plain
cross-entropy on every voxel of the grid, occluded ones included, because the labels are complete.
We evaluate each model with the weights saved after its last epoch.

| Experiment | Owner | What it does | Code | Results |
|---|---|---|---|---|
| E1 Visibility regions and evaluation | Hriday Ampavatina | Labels every voxel as visible, occluded or unobserved, scores predictions per region, and runs a visible-only reference | `occvis/visibility.py`, `occvis/metrics.py`, `scripts/make_regions.py`, `scripts/evaluate.py`, `scripts/reference.py` | `results/regions`, `results/visible_oracle` |
| E2 Depth-based model | Aditya Hegde | Lift-Splat-Shoot view transform [4], as used by BEVDet [5] and FlashOcc [6] | `occvis/lift_lss.py` | `results/lss` |
| E3 Projection model | Pramod Yadav | Each voxel samples the image features it projects to, as in MonoScene [7] and Simple-BEV [8] | `occvis/lift_proj.py` | `results/proj` |
| Shared | All | Data loader, network, training, comparison tables and figures | `occvis/data.py`, `occvis/model.py`, `scripts/train.py`, `scripts/predict.py`, `scripts/compare.py`, `scripts/show_frame.py` | `results/tables.md`, `results/figures` |

## Data

UniOcc-CARLA at 2 Hz has 1,200 training frames from ten scenes (Town01, Town01_Opt, Town02, Town03,
Town04, Town04_Opt, Town06, Town10HD, Town10HD_Opt and Town15) and 360 validation frames from three
other scenes (Town05, Town05_Opt and Town07), so no validation town appears in training. The report
calls these 360 frames the test set. Each frame has four 800 by 800 cameras (front, left, right and
back, each with a 110 degree field of view) and a 200 by 200 by 16 grid of 0.4 m voxels that covers
40 m around the car. The validation frames contain five of the ten classes: car, vegetation, road,
terrain and building. The labels line up with the LiDAR points only when the grid starts 2.2 m below
the LiDAR, which is the ego origin, and `occvis/data.py` also converts UniOcc's camera poses (x
forward, y left, z up) to OpenCV axes. We picked UniOcc-CARLA over CarlaOcc [3] because its 2 Hz
release is about 13 GB, while CarlaOcc is 1.15 TB.

## Regions and metrics

`occvis/visibility.py` casts one ray per pixel of every camera (2.56 million rays per frame) through
the labeled grid in 0.1 m steps. Every voxel a ray passes before or at its first occupied voxel is
visible. A voxel whose center projects inside a camera image but that no ray reaches is occluded.
For each occluded voxel, we record how far behind the first surface it is, in four bands (0 to 1, 1
to 3, 3 to 10 and over 10 m). A voxel outside all four images is unobserved. Our visible region
agrees with UniOcc's own camera mask on 83.5 percent of voxels. Most of the difference is voxels our
full-resolution rays reach and the dataset's mask leaves out, and 94 percent of those are more than
20 m away (`results/regions/visibility_checks.json`).

`occvis/metrics.py` counts every voxel by region, distance band, true class and predicted class.
From those counts, occupancy IoU, precision and recall treat every class except free as occupied.
Recall is the share of occupied voxels a model also predicts as occupied, and IoU divides the
correctly predicted occupied voxels by every voxel that is occupied in the labels, the prediction or
both. The mIoU averages the per-class IoU over the classes with at least 100 labeled voxels in that
region. We also report what share of a model's correctly predicted occupied voxels fall in each
region, which shows how much of its full-grid score comes from space the cameras see. Road and
terrain usually continue behind whatever hides them, so a model can score on hidden ground without
inferring anything about hidden objects. We also score objects alone, counting road and terrain as
free, and report what share of each model's hits are road or terrain.

## Results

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
above 30.9 on the full grid must be predicting occupied voxels the cameras can't see.

| Model | Full-grid IoU | Visible IoU | Occluded IoU | Occluded recall | Hits in visible space | Object IoU, visible | Object IoU, occluded |
|---|---|---|---|---|---|---|---|
| LSS (E2) | 22.4 | 40.8 | 13.9 | 16.7 | 55.4% | 1.0 | 1.0 |
| Projection (E3) | 22.7 | 43.1 | 13.6 | 15.9 | 56.4% | 1.5 | 1.0 |
| Visible-only reference | 30.9 | 100.0 | 0.0 | 0.0 | 100.0% | 100.0 | 0.0 |

The LSS and projection models score an occupancy IoU of 22.4 and 22.7 on the full grid, below the
30.9 of the visible-only reference, so neither predicts enough hidden occupied voxels to make up for
what it misses in view. Their hidden predictions still count, because setting every prediction
outside the visible region to free lowers the two scores to 14.1 and 14.2 (Table 10 of
`results/tables.md`). Each scores about three times higher in visible space than in occluded space
(40.8 against 13.9 for LSS and 43.1 against 13.6 for projection). Of their hits, 55.4 and 56.4
percent are in visible space, which holds only 30.9 percent of the occupied voxels.

In hidden space, the models get ground right and little else. Road and terrain make up 95.5 percent
of the LSS model's hits and 96.4 percent of the projection model's, and 91.4 and 93.2 percent of
their hits in occluded space. With road and terrain counted as free, both models score an object IoU
between 1.0 and 1.5 in visible and occluded space alike, so they barely predict cars, buildings or
vegetation anywhere. About half of each model's occluded hits (50.4 and 54.1 percent) are ground
that's in view from above but that no pixel ray happened to reach, mostly 20 m or more from the car,
where neighboring rays hit the road more than a voxel apart. Without that ground, occluded recall is
10.3 and 9.0 percent (`results/regions/visibility_checks.json`). Recall behind a surface follows the
class mix there. In the first meter, where 84.5 percent of the occupied voxels are objects, the two
models recall 4.4 and 3.7 percent of the occupied voxels there. At 1 to 3 m behind, where 63.5
percent are road or terrain, recall peaks at 37.6 and 36.4 percent (Table 3 of `results/tables.md`
has the class mix at each depth).

Visible IoU falls with distance for both models, from 66.0 and 65.3 within 10 m to 26.0 and 29.0 at
30 to 40 m. Occluded IoU stays between 10.0 and 17.0 at every distance up to 40 m. The two lifters
differ far less than the two regions do. The projection model is more precise in visible space (82.5
against 73.1 percent), and LSS recovers slightly more hidden voxels (occluded recall 16.7 against
15.9 percent). We trained the projection model twice with the same settings because the predictions
from its first run were lost. The projection scores in this section come from the second run, and
the first run's scores (in commit `382ec2c`) differ from them by at most 2.0 points on every score
in Table II and Fig. 4 of the report. The 9.4-point gap in visible precision is well above that, and
the gaps under 1 point, in full-grid IoU and occluded recall, may be noise.

Both models were trained on 1,200 frames with plain cross-entropy and no depth supervision, and the
labels mark buildings and cars as thin shells with free space inside. Under these conditions, both
designs learn ground and almost no objects. These results show that their hidden-space scores come
from ground, and they can't say whether the same designs would infer hidden objects with more data
or with a loss that weights rare classes. `results/tables.md` has every table, and
`results/figures` has plots of the scores by region, depth and distance, plus one validation frame
with each model's hits and misses.

## Repository layout

```
occvis/          data loading, visibility regions, the two lifters, the shared network and the metrics
scripts/         one script per step: download, regions, training, prediction, evaluation, tables, figures, timing
results/         metrics, training logs and run metadata for each model, region statistics, tables and figures
docs/proposal/   the September proposal as submitted
```

## Report map

The final report's tables and figures come from these files. Every number in it can be checked against
them.

| Report | Results file | Script |
|---|---|---|
| Table I, where the occupied voxels are | `results/regions/stats.json` | `scripts/make_regions.py` |
| Table II and Fig. 3, scores by region | `results/{lss,proj,visible_oracle}/metrics.json`, Table 4 of `results/tables.md` | `scripts/evaluate.py`, `scripts/reference.py`, `scripts/compare.py` |
| Section IV-C, each model with its hidden predictions set to free | Table 10 of `results/tables.md`, from `results/{lss,proj}/counts.npz` | `scripts/compare.py` |
| Fig. 4, depth behind the surface and distance | the same `metrics.json` files, Tables 5 and 6 of `results/tables.md` | `scripts/evaluate.py`, `scripts/compare.py` |
| Table III, lifter ablation | `metrics.json`, `results/timing.json`, `results/{lss,proj}/meta.json` and `train_log.csv` | `scripts/timing.py`, `scripts/train.py` |
| Table IV, objects alone and the classes of each model's hits | Tables 8 and 9 of `results/tables.md` | `scripts/evaluate.py`, `scripts/compare.py` |
| Section IV-D, the class mix behind the surface | Table 3 of `results/tables.md`, from `results/lss/counts.npz` | `scripts/compare.py` |
| Section V-B, ground seen at a grazing angle | `results/regions/visibility_checks.json` | `scripts/visibility_checks.py` |
| Section V-C and Fig. 5, one test frame | `results/example_frame.json` | `scripts/paper_figures.py` |
| Figs. 1 to 5 as vector PDFs | the files above, plus the predictions for frame 60 of `scene_Town05` | `scripts/paper_figures.py` |

`results/timing.json` was measured on one RTX 5070 Ti with the same validation frame for both
models. The first projection run's metrics are in commit `382ec2c`, and its scores differ from the
second run's by at most 2.0 points on every score in Table II and Fig. 4. `results/proj/meta.json`
names commit `e970c6f`, the checkout the second run trained from. That commit became `7c9ca66` when
Pramod's commits were rebased onto `main`, and the code it trained with matches `main` apart from
one docstring.

## Reproduce

Training needs one CUDA GPU, and the other steps also run on a CPU, though the ray casting is slower
there. We trained with Python 3.12 and PyTorch 2.8, and an RTX 50-series GPU needs a PyTorch build
for CUDA 12.8 or newer. The commands below run the depth-based model, and replacing `lss` with
`proj` runs the projection model. `DATA`, `PRED` and `RUNS` are any local folders.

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
python scripts/show_frame.py --root DATA --frame scene_Town05:60 --pred LSS=PRED/lss Projection=PRED/proj --out results/figures/example_frame.png
python scripts/timing.py --root DATA --out results/timing.json
python scripts/visibility_checks.py --root DATA --pred PRED/lss PRED/proj
python scripts/paper_figures.py --root DATA --pred PRED/lss PRED/proj --out figures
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
