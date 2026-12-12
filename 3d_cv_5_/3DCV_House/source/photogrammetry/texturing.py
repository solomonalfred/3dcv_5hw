"""Transfer registered photos to a mesh with visibility-tested, padded UV charts."""

from dataclasses import dataclass

import cv2
import numpy as np


def _project(view, points):
    """Return OpenCV pixel coordinates and optical-axis depth."""
    relative = points - np.asarray(view.center, np.float32)
    camera = np.einsum("ij,nj->ni", np.asarray(view.R, np.float32), relative)
    pixels = np.einsum("ij,nj->ni", np.asarray(view.K, np.float32)[:2], camera)
    pixels /= np.maximum(camera[:, 2:], 1e-8)
    return pixels, camera[:, 2]


def _visibility(view, depth, vertices, faces, colors, centers, normals):
    """Score only triangles observed by this camera at the measured depth."""
    height, width = depth.shape
    pixels, z = _project(view, vertices)
    inside = (
        (z > 0)
        & (pixels[:, 0] >= 1)
        & (pixels[:, 0] < width - 2)
        & (pixels[:, 1] >= 1)
        & (pixels[:, 1] < height - 2)
    )
    (ids,) = np.where(inside[faces].all(axis=1))
    if not len(ids):
        return ids, np.empty(0, np.float32)
    corners = faces[ids]
    px = pixels[corners]
    tests = np.concatenate((px, px.mean(axis=1, keepdims=True)), axis=1)
    u, v = np.moveaxis(np.rint(tests).astype(np.int32), -1, 0)
    depths = np.concatenate((z[corners], z[corners].mean(axis=1, keepdims=True)), axis=1)
    observed = depth[v, u]
    relative_error = (observed - depths) / depths
    measured = (observed > 0) & np.isfinite(observed)
    consistent = measured & (np.abs(relative_error) < 0.023)
    occluded = measured & (relative_error < -0.025)
    usable = (consistent.sum(axis=1) >= 2) & ~occluded.any(axis=1)
    ids = ids[usable]
    if not len(ids):
        return ids, np.empty(0, np.float32)
    error = np.where(consistent, np.abs(relative_error), 0.016)[usable].mean(axis=1)
    ray = centers[ids] - np.asarray(view.center, np.float32)
    cosine = np.abs(np.einsum("ij,ij->i", ray, normals[ids]))
    cosine /= np.maximum(np.linalg.norm(ray, axis=1), 1e-8)
    bgr = view.image[v[usable, :3], u[usable, :3]]
    deviation = np.abs(bgr[:, :, ::-1].astype(np.float32) - colors[faces[ids]])
    color_error = deviation.mean(axis=(1, 2))
    # A more frontal, higher-resolution view is useful only when the geometry
    # and colour agree. Prefer the less distorted centre of the photograph.
    pixel = tests[usable, 3]
    border = np.minimum(pixel, np.array([width - 1, height - 1], np.float32) - pixel)
    edge = np.clip(border.min(axis=1) / (0.08 * min(width, height)), 0, 1)
    focal = np.sqrt(view.K[0, 0] * view.K[1, 1])
    importance = focal / depths[usable, 3]
    quality = np.sqrt(cosine) * (0.8 + 0.2 * edge) / (1 + error * 38 + color_error / 95)
    score = np.where((cosine > 0.075) & (color_error < 105), importance * quality, 0)
    return ids, score.astype(np.float32)


def _adjacent_faces(faces, vertex_count):
    """Pair oppositely or identically wound triangles along shared edges."""
    faces = faces.astype(np.int64, copy=False)
    next_vertex = np.roll(faces, -1, axis=1)
    key = np.minimum(faces, next_vertex) * vertex_count + np.maximum(faces, next_vertex)
    order = np.argsort(key.ravel())
    sorted_keys = key.ravel()[order]
    (matches,) = np.where(sorted_keys[:-1] == sorted_keys[1:])
    first, second = order[matches], order[matches + 1]
    neighbours = np.full((len(faces), 3), -1, np.int32)
    neighbours.flat[first] = second // 3
    neighbours.flat[second] = first // 3
    return neighbours


def _camera_labels(vertices, faces, colors, views, maps):
    triangles = vertices[faces]
    centers = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    del triangles
    # Bound memory independently of the size of the image collection.
    labels = np.full((len(faces), min(len(views), 4)), -1, np.int32)
    scores = np.zeros(labels.shape, np.float32)
    for camera_id, (view, depth) in enumerate(zip(views, maps)):
        if depth.shape != view.image.shape[:2]:
            raise ValueError("The depth and colour image resolutions must agree")
        ids, candidate = _visibility(view, depth, vertices, faces, colors, centers, normals)
        if not len(ids):
            continue
        slots = scores[ids].argmin(axis=1)
        better = candidate > scores[ids, slots]
        indices = ids[better], slots[better]
        scores[indices] = candidate[better]
        labels[indices] = camera_id
    rows = np.arange(len(faces))
    selected = labels[rows, scores.argmax(axis=1)]
    if len(views) < 2:
        return selected
    scores /= np.maximum(scores.max(axis=1, keepdims=True), 1e-12)
    neighbours = _adjacent_faces(faces, len(vertices))
    alignment = np.abs(np.einsum("ij,ikj->ik", normals, normals[neighbours]))
    smoothness = np.where(neighbours >= 0, np.clip((alignment - 0.65) / 0.35, 0, 1), 0)
    # Alternating updates favour shared charts along smooth surfaces. Invalid
    # projections never become candidates, even when a neighbour uses them.
    for _ in range(2):
        for offset in (0, 1):
            block = rows[offset::2]
            local = scores[block].copy()
            for edge in range(3):
                other = selected[neighbours[block, edge]]
                same = (labels[block] == other[:, None]) & (other[:, None] >= 0)
                local += 0.24 * same * smoothness[block, edge, None]
            selected[block] = labels[block, local.argmax(axis=1)]
    return selected


@dataclass
class _Chart:
    camera: int
    faces: np.ndarray
    x: int
    y: int
    width: int
    height: int


def _charts(views, vertices, faces, labels):
    """Group neighbouring projections; avoid whole photos for tiny patches."""
    charts = []
    for camera_id in np.unique(labels[labels >= 0]):
        view = views[camera_id]
        height, width = view.image.shape[:2]
        (ids,) = np.where(labels == camera_id)
        px, _ = _project(view, vertices[faces[ids]].reshape(-1, 3))
        px = px.reshape(-1, 3, 2)
        # A face belongs to one chart even if it straddles a cell boundary.
        tile = max(192, max(width, height) // 4)
        cells = (px.mean(axis=1) / tile).astype(np.int32)
        key = cells[:, 1] * (1 + width // tile) + cells[:, 0]
        order = np.argsort(key)
        for group in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
            patch = px[group]
            x, y = np.maximum(0, np.floor(patch.min(axis=(0, 1))).astype(int) - 1)
            end = np.ceil(patch.max(axis=(0, 1))).astype(int) + 2
            x1, y1 = np.minimum((width, height), end)
            charts.append(_Chart(int(camera_id), ids[group], x, y, x1 - x, y1 - y))
    return sorted(charts, key=lambda chart: chart.height, reverse=True)


def _layout(charts, size, padding):
    """Shelf packing with a common scale so source resolution is preserved."""
    scale = 1.0
    for _ in range(30):
        x, y, row_height = 0, 2 * padding + 2, 0
        layout = []
        for chart in charts:
            w, h = max(1, round(chart.width * scale)), max(1, round(chart.height * scale))
            if x + w + 2 * padding > size:
                x, y, row_height = 0, y + row_height, 0
            layout.append((x + padding, y + padding, w, h))
            row_height = max(row_height, h + 2 * padding)
            x += w + 2 * padding
        total_height = y + row_height
        widest = max(w for _, _, w, _ in layout) + 2 * padding
        if total_height <= size and widest <= size:
            return layout, total_height
        scale *= min(0.95, 0.96 * np.sqrt(size / total_height), 0.96 * size / widest)
    raise ValueError("Texture atlas too small for the number of source charts")


def _paint(atlas, rect, chart, source, projected, padding):
    """Mask unsupported parts of the source photo and extrude chart borders."""
    x, y, w, h = rect
    crop = source[chart.y : chart.y + chart.height, chart.x : chart.x + chart.width]
    pixels = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA)
    mask = np.zeros((h + padding * 2, w + padding * 2), np.uint8)
    # Fixed-point rasterization avoids gaps between neighbouring triangles.
    triangles = np.rint((projected + padding - 0.5) * 16).astype(np.int32)
    for triangle in triangles:
        cv2.fillConvexPoly(mask, triangle, 1, shift=4)
    if not np.any(mask):
        return
    # Pad the chart after masking, so the mip chain never pulls in unrelated
    # background pixels from the surrounding photo or an adjacent chart.
    region = atlas[y - padding : y + h + padding, x - padding : x + w + padding]
    interior = region[padding : padding + h, padding : padding + w]
    interior_mask = mask[padding : padding + h, padding : padding + w].astype(bool)
    interior[interior_mask] = pixels[interior_mask]
    distance, nearest = cv2.distanceTransformWithLabels(
        1 - mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    border = (distance > 0) & (distance <= padding + 1)
    region[border] = region[mask > 0][nearest[border] - 1]


def texture_mesh(vertices, faces, colors, views, maps, *, atlas_size=4096):
    """Return a seam-split GLB mesh, top-left UVs, PNG atlas and coverage stats."""
    if len(views) != len(maps) or not views:
        raise ValueError("Provide one depth map for each registered view")
    if atlas_size < 128 or atlas_size > 16384:
        raise ValueError("Texture atlas size must be in [128, 16384]")
    vertices = np.asarray(vertices, np.float32)
    faces = np.asarray(faces, np.int64)
    colors = np.asarray(colors, np.uint8)
    labels = _camera_labels(vertices, faces, colors, views, maps)
    charts = _charts(views, vertices, faces, labels)
    padding = min(7, max(2, atlas_size // 512))
    if charts:
        layout, height = _layout(charts, atlas_size, padding)
        width = max(x + w + padding for x, _, w, _ in layout)
        atlas = np.full((height, width, 3), 255, np.uint8)
    else:
        layout = []
        atlas = np.full((16, 16, 3), 255, np.uint8)
    chart_ids = np.zeros(len(faces), np.int64)
    for index, chart in enumerate(charts, 1):
        chart_ids[chart.faces] = index
    # UV discontinuities alone require duplicated vertices. Chart 0 remains
    # white, multiplying the original RGB for faces lacking a valid camera.
    keys, remapped = np.unique(chart_ids[:, None] * len(vertices) + faces, return_inverse=True)
    remapped = remapped.reshape(faces.shape).astype(np.uint32)
    original = keys % len(vertices)
    vertex_charts = keys // len(vertices)
    out_vertices = vertices[original]
    out_colors = colors[original].copy()
    out_colors[vertex_charts > 0] = 255
    texels = np.full((len(original), 2), padding + 0.5, np.float32)
    for index, (chart, rect) in enumerate(zip(charts, layout), 1):
        view = views[chart.camera]
        start, stop = np.searchsorted(vertex_charts, (index, index + 1))
        px, _ = _project(view, out_vertices[start:stop])
        x, y, w, h = rect
        local = (px + 0.5 - (chart.x, chart.y)) * (w / chart.width, h / chart.height)
        texels[start:stop] = local + (x, y)
        triangles = local[remapped[chart.faces].astype(np.int64) - start]
        _paint(atlas, rect, chart, view.image, triangles, padding)
    height, width = atlas.shape[:2]
    texels /= (width, height)
    success, data = cv2.imencode(".png", atlas, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not success:
        raise RuntimeError("Could not encode the photo texture")
    stats = {
        "textured_faces": int((labels >= 0).sum()),
        "texture_coverage": float((labels >= 0).mean()),
        "texture_views": len({chart.camera for chart in charts}),
        "texture_charts": len(charts),
        "texture_size": [int(width), int(height)],
    }
    return out_vertices, remapped, out_colors, texels, data.tobytes(), stats
