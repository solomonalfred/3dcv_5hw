"""Projective TSDF fusion and color sampling in the estimated world frame.

Voxels near measured surfaces are visited in small blocks. The zero contour
uses surface nets: only edges with observations on both sides can create a
face. Unknown space is never assigned an artificial inside/outside sign.
"""

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree


_BLOCK = 4
_BATCH = 2048
_OFFSETS = np.indices((_BLOCK,) * 3, dtype=np.int32).reshape(3, -1).T


def _unproject(view, depth, step=1, limit=None):
    down = depth[::step, ::step]
    ids = np.flatnonzero((down > 0) & np.isfinite(down))
    if limit is not None and len(ids) > limit:
        ids = ids[np.linspace(0, len(ids) - 1, limit, dtype=np.int64)]
    v, u = np.divmod(ids, down.shape[1])
    z = down[v, u]
    camera = np.column_stack((u * step, v * step, np.ones_like(z)))
    camera = (camera @ np.linalg.inv(view.K).T) * z[:, None]
    return camera @ view.R + view.center


def _volume(views, maps, resolution):
    samples = [_unproject(v, d, step=3, limit=2800) for v, d in zip(views, maps)]
    points = np.concatenate(samples)
    if len(points) < 30:
        raise ValueError("Too few valid measurements to define a fusion volume")
    # Permit thin peripheral objects, but prevent a few distant mismatches
    # from determining the voxel size for the entire scene.
    a, lo, hi, b = np.quantile(points, [0.001, 0.02, 0.98, 0.999], axis=0)
    allowance = 0.30 * np.max(hi - lo)
    start = np.maximum(a, lo - allowance)
    stop = np.minimum(b, hi + allowance)
    span = stop - start
    if np.max(span) <= 1e-10:
        raise ValueError("The estimated surface has no spatial extent")
    voxel = np.max(span) / resolution
    while True:
        shape = _BLOCK * np.ceil((span / voxel + 10) / _BLOCK).astype(np.int64)
        # Two floating-point fields plus support counts. Also leave room for
        # the marching and graph workspaces on low-memory CPU machines.
        if np.prod(shape) <= 25_000_000:
            break
        voxel *= 1.01 * (np.prod(shape) / 25_000_000) ** (1 / 3)
    return start - 4.5 * voxel, float(voxel), shape


def _active_blocks(view, depth, origin, voxel, shape):
    # Sample about twice per block, leaving an extra block for the truncation
    # band, perspective foreshortening and samples close to block boundaries.
    nonzero = depth[::8, ::8]
    valid = nonzero[(nonzero > 0) & np.isfinite(nonzero)]
    if not len(valid):
        return np.empty((0, 3), dtype=np.int32)
    step = int(np.clip(voxel * 1.6 * view.K[0, 0] / np.median(valid), 1, 8))
    xyz = _unproject(view, depth, step)
    blocks = np.floor((xyz - origin) / (voxel * _BLOCK)).astype(np.int32)
    dims = shape // _BLOCK
    blocks = blocks[((blocks >= 0) & (blocks < dims)).all(axis=1)]
    occupied = np.zeros(dims, dtype=bool)
    occupied[tuple(blocks.T)] = True
    return np.argwhere(ndimage.maximum_filter(occupied, size=3)).astype(np.int32)


def _project(xyz, matrix, offset, shape):
    # Explicit, contiguous row transforms avoid dispatching a threaded BLAS
    # operation for each small block.
    u, v, z = np.einsum("ij,kj->ik", matrix, xyz, optimize=False) + offset[:, None]
    good = z > 1e-8
    np.divide(u, z, out=u, where=good)
    np.divide(v, z, out=v, where=good)
    good &= (u >= 0) & (v >= 0) & (u <= shape[1] - 1) & (v <= shape[0] - 1)
    ids = np.flatnonzero(good)
    return ids, np.rint(u[ids]).astype(np.int32), np.rint(v[ids]).astype(np.int32), z[ids]


def _integrate(views, maps, origin, voxel, shape, min_views):
    field = np.zeros(shape, np.float32)
    weights = np.zeros(shape, np.float32)
    support = np.zeros(shape, np.uint16)
    band = 3.2 * voxel
    for view, depth in zip(views, maps):
        blocks = _active_blocks(view, depth, origin, voxel, shape)
        camera = view.K @ view.R
        matrix = (camera * voxel).astype(np.float32)
        offset = (camera @ (origin - view.center)).astype(np.float32)
        for batch in range(0, len(blocks), _BATCH):
            starts = blocks[batch : batch + _BATCH] * _BLOCK
            coords = (starts[:, None, :] + _OFFSETS).reshape(-1, 3)
            ids, u, v, z = _project(coords.astype(np.float32), matrix, offset, depth.shape)
            measured = depth[v, u]
            distance = (measured - z) / band
            valid = (measured > 0) & (np.abs(distance) < 1)
            index = tuple(coords[ids[valid]].T)
            distance = distance[valid]
            weight = 1 - 0.75 * distance**2
            # Block coordinates are disjoint, so each camera votes once.
            field[index] += weight * distance
            weights[index] += weight
            support[index] += 1
    known = support >= min_views
    np.divide(field, weights, out=field, where=known)
    field[~known] = np.nan
    return field, int(np.count_nonzero(known))


def _surface_nets(field):
    shape = np.array(field.shape)
    stride = np.array([shape[1] * shape[2], shape[2], 1], dtype=np.int64)
    quadrangles, roots = [], []
    for axis in range(3):
        # The four cells touching each oriented grid edge form a quad.
        a = [slice(1, -1)] * 3
        b = a.copy()
        a[axis] = slice(None, -1)
        b[axis] = slice(1, None)
        low, high = field[tuple(a)], field[tuple(b)]
        crossings = ((low < 0) & (high >= 0)) | ((high < 0) & (low >= 0))
        idx = np.nonzero(crossings)
        if not len(idx[0]):
            continue
        x, y = low[idx], high[idx]
        base = np.column_stack(idx)
        base[:, (axis + 1) % 3] += 1
        base[:, (axis + 2) % 3] += 1
        p, q = stride[(axis + 1) % 3], stride[(axis + 2) % 3]
        quad = (base @ stride)[:, None] - np.array([0, p, p + q, q])
        flip = x >= 0
        quad[flip] = quad[flip, ::-1]
        roots_axis = base.astype(np.float32)
        roots_axis[:, axis] += x / (x - y)
        quadrangles.append(quad)
        roots.append(roots_axis)
    if not roots:
        raise ValueError(
            "No supported zero crossings. Check overlap or lower the minimum view count."
        )
    cells, inverse = np.unique(np.concatenate(quadrangles).ravel(), return_inverse=True)
    faces = inverse.reshape(-1, 4)
    count = np.bincount(inverse)
    roots = np.concatenate(roots)
    vertices = np.column_stack(
        [np.bincount(inverse, weights=np.repeat(coords, 4)) / count for coords in roots.T]
    ).astype(np.float32)
    # Weak centering avoids zero-area triangles for exact voxel-grid coincidences.
    centers = np.column_stack(np.unravel_index(cells, shape)).astype(np.float32) + 0.5
    vertices += 0.035 * (centers - vertices)
    faces = faces[(count[faces] >= 2).all(axis=1)]
    if len(faces) < 4:
        raise ValueError("Insufficient supported surface area to construct a mesh")
    d02 = vertices[faces[:, 0]] - vertices[faces[:, 2]]
    d13 = vertices[faces[:, 1]] - vertices[faces[:, 3]]
    rotate = np.sum(d02 * d02, axis=1) > np.sum(d13 * d13, axis=1)
    faces[rotate] = faces[rotate][:, [1, 2, 3, 0]]
    faces = np.vstack((faces[:, [0, 1, 2]], faces[:, [2, 3, 0]]))
    return vertices, faces


def _clean(vertices, faces):
    pairs = faces[:, [0, 1, 2, 0]]
    graph = sparse.coo_matrix(
        (np.ones(3 * len(faces), np.float32), (pairs[:, :-1].ravel(), pairs[:, 1:].ravel())),
        shape=(len(vertices), len(vertices)),
    ).tocsr()
    _, labels = sparse.csgraph.connected_components(graph, directed=False)
    counts = np.bincount(labels[faces[:, 0]])
    threshold = max(8, min(160, int(np.max(counts) * 0.001)))
    keep = counts[labels[faces[:, 0]]] >= threshold
    if not np.any(keep):
        raise ValueError("All candidate faces belonged to isolated noise fragments")
    # A gentle positive/negative Laplacian pair reduces quantization noise.
    graph = graph + graph.T
    area = np.maximum(np.asarray(graph.sum(axis=1)), 1)
    for alpha in (0.36, -0.27):
        vertices += alpha * ((graph @ vertices) / area - vertices)
    indices, inverse = np.unique(faces[keep].ravel(), return_inverse=True)
    return vertices[indices], inverse.reshape(-1, 3).astype(np.uint32)


def _colors(vertices, faces, views, maps, voxel):
    normals = np.zeros_like(vertices)
    a, b, c = vertices[faces.T]
    triangles = np.cross(b - a, c - a)
    for corner in faces.T:
        for axis in range(3):
            normals[:, axis] += np.bincount(corner, triangles[:, axis], minlength=len(vertices))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    total = np.zeros(len(vertices), np.float32)
    rgb = np.zeros_like(vertices)
    for view, depth in zip(views, maps):
        matrix = np.asarray(view.K @ view.R, np.float32)
        offset = np.asarray(-matrix @ view.center, np.float32)
        ids, u, v, z = _project(vertices, matrix, offset, depth.shape)
        measured = depth[v, u]
        difference = (measured - z) / (1.7 * voxel + 0.0025 * z)
        valid = (measured > 0) & (np.abs(difference) < 1)
        if not np.any(valid):
            continue
        ids, u, v = ids[valid], u[valid], v[valid]
        rays = view.center - vertices[ids]
        distance = np.linalg.norm(rays, axis=1)
        cosine = np.einsum("ij,ij->i", normals[ids], rays) / np.maximum(distance, 1e-10)
        weight = (
            np.maximum(cosine, 0.025)
            * (1.0 - 0.85 * difference[valid] ** 2)
            * (view.K[0, 0] / np.maximum(distance, 1e-10))
        ) ** 2
        rgb[ids] += view.image[v, u, ::-1] * weight[:, None]
        total[ids] += weight
    seen = total > 0
    if not np.any(seen):
        raise ValueError("No surface vertex projects to a supported color measurement")
    rgb[seen] /= total[seen, None]
    if not np.all(seen):
        _, nearest = cKDTree(vertices[seen]).query(vertices[~seen])
        rgb[~seen] = rgb[seen][nearest]
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), float(seen.mean())


def fuse(views, maps, *, resolution=320, min_views=2):
    """Fuse camera-Z maps to a colored triangular mesh in reconstruction units."""
    if len(views) != len(maps) or not views:
        raise ValueError("Each calibrated view needs a depth map")
    if not 1 <= min_views <= len(views) or resolution < 32:
        raise ValueError("Invalid fusion resolution or minimum view count")
    origin, voxel, shape = _volume(views, maps, resolution)
    field, supported = _integrate(views, maps, origin, voxel, shape, min_views)
    vertices, faces = _surface_nets(field)
    del field
    vertices, faces = _clean(vertices, faces)
    vertices = (vertices * voxel + origin).astype(np.float32)
    rgb, painted = _colors(vertices, faces, views, maps, voxel)
    diagnostics = {
        "grid_shape": shape.tolist(),
        "voxel_size": voxel,
        "grid_origin": origin.tolist(),
        "min_views": int(min_views),
        "supported_voxels": supported,
        "direct_color_fraction": painted,
    }
    return vertices, faces, rgb, diagnostics
