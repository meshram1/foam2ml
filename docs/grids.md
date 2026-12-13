# Grids for FNOs

Neural operators such as FNOs need a regular grid. `to_grid` resamples a 2D case onto one.

```python
from foam2ml import Case, patch_bounds, to_grid

case = Case("airFoil2D")
gs = to_grid(case, fields=["U", "p"], shape=(192, 96),
             bounds=patch_bounds(case.mesh, "walls", pad=0.6))

gs.x_names            # ['mask', 'sdf', 'pos_x', 'pos_y']
gs.y_names            # ['U_x', 'U_y', 'p']
x, y = gs.to_torch()  # (4, 192, 96) inputs, (3, 192, 96) targets
```

![The mask and signed-distance inputs with the resampled pressure](img/grid_channels.png)

## How it resamples

- Each pixel is located in the mesh cell that actually contains it, so values never cross a solid body.
- Values use a finite-volume linear reconstruction from that cell (`method="linear"`), or the plain cell value (`method="cell"`).
- Pixels in solids are set to zero in `y` and to 0 in `mask`, so you can leave them out of your loss.
- `sdf` is the distance to the nearest wall, negative inside solids. Choose the patches with `walls=[...]`, or leave the channel out with `walls=[]`.

## Back to the mesh

To score a prediction on the mesh, sample it at the cell centres:

```python
points = case.mesh.cell_centres[:, :2]
on_mesh = gs.sample(prediction, points)    # prediction: (C, nx, ny) -> (n_points, C)
```

Points outside the grid get clamped to its edge, so select the cells inside `bounds` first. The tutorial does this.

## Limits

`to_grid` handles 2D meshes only. For a large external-flow domain, use `patch_bounds` to crop around the body, as above. Otherwise the pixels will be much coarser than the cells near it.
