"""One video frame: the six camera images with 3D boxes, next to a top view (BEV).

Boxes are nuScenes records (app/eval/nuscenes_results.py) in the world frame. Each goes
  world -> ego -> pixels of the top view (forward up, left on the left), and
  world -> reference -> camera -> pixels, with the camera's pose at its own capture time.
Detections are coloured by group, labelled boxes (ground truth) are green.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bev_perception.base.common.rotation import pose
from bev_perception.base.config.video import VideoConfig
from bev_perception.base.schema.multi_camera_frame import MultiCameraFrame

# camera views as seen from above: front row, then back row
GRID = (
    ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"),
    ("CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"),
)
GROUND_TRUTH = (60, 220, 90)
GROUPS = {
    "vehicle": ((255, 150, 40), ("car", "truck", "bus", "trailer", "construction_vehicle")),
    "pedestrian": ((90, 190, 255), ("pedestrian",)),
    "cycle": ((255, 110, 220), ("bicycle", "motorcycle")),
    "cone / barrier": ((255, 235, 80), ("traffic_cone", "barrier")),
}
COLOR = {name: color for color, names in GROUPS.values() for name in names}
BACKGROUND, GRID_LINE, TEXT = (24, 26, 30), (70, 74, 82), (225, 228, 232)

# corner signs along (length, width, height): 0-3 front face, 4-7 back face, same order
_SIGNS = np.array(
    [
        [1, 1, 1], [1, -1, 1], [1, -1, -1], [1, 1, -1],
        [-1, 1, 1], [-1, -1, 1], [-1, -1, -1], [-1, 1, -1],
    ]
)  # fmt: skip
EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7),
)  # fmt: skip
FRONT_CROSS = ((0, 2), (1, 3))  # an X on the front face shows the heading
NEAR_M = 0.1  # edges are cut at this depth: points behind a camera have no projection


def box_corners(record: dict) -> np.ndarray:
    """Goal: (8, 3) corners, in the record's frame (world), m. Corners 0-3 are the front face.

    nuScenes size is (w, l, h); the box's own axes are x = length (heading), y = width, z = up."""
    width, length, height = record["size"]
    t = pose(record["rotation"], record["translation"])
    return _SIGNS * [length / 2, width / 2, height / 2] @ t[:3, :3].T + t[:3, 3]


def transform(t: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(4, 4) rigid transform applied to (N, 3) points."""
    return points @ t[:3, :3].T + t[:3, 3]


def project_edge(a: np.ndarray, b: np.ndarray, k: np.ndarray) -> list[tuple] | None:
    """Goal: a 3D segment as two pixels, or None if it is entirely behind the camera.

    Inputs: a, b (3,) end points in the camera frame (z forward), m; k (3, 3). The part nearer
    than NEAR_M is cut off first."""
    if max(a[2], b[2]) <= NEAR_M:
        return None
    if a[2] < NEAR_M:
        a = a + (b - a) * (NEAR_M - a[2]) / (b[2] - a[2])
    elif b[2] < NEAR_M:
        b = b + (a - b) * (NEAR_M - b[2]) / (a[2] - b[2])
    pixels = np.stack([a, b]) @ k.T
    return [tuple(p[:2] / p[2]) for p in pixels]


def draw_camera(
    path: str,
    k: np.ndarray,
    camera_from_world: np.ndarray,
    boxes: list[tuple[dict, tuple, int]],
    size: tuple[int, int],
    font,
) -> Image.Image:
    """Goal: one camera image of `size` (w, h) px with boxes drawn on it.

    Inputs: k (3, 3) of the original image; camera_from_world (4, 4); boxes as (record, colour,
    line width). Detections at least three text lines tall also get a class and score label
    (smaller, distant ones would cover each other)."""
    with Image.open(path) as file:
        scale = np.diag([size[0] / file.width, size[1] / file.height, 1.0])
        image = file.convert("RGB").resize(size)
    k = scale @ k
    draw = ImageDraw.Draw(image)
    for record, color, line_width in boxes:
        corners = transform(camera_from_world, box_corners(record))
        for i, j in EDGES + FRONT_CROSS:
            if line := project_edge(corners[i], corners[j], k):
                draw.line(line, fill=color, width=line_width if (i, j) in EDGES else 1)
        if "detection_score" not in record or corners[:, 2].min() <= NEAR_M:
            continue
        pixels = (corners @ k.T / corners[:, 2:])[:, :2]
        (u, v), bottom = pixels.min(0), pixels[:, 1].max()  # top left of the drawn box
        label = f"{record['detection_name']} {record['detection_score']:.2f}"
        if bottom - v >= 3 * font.size and -20 < u < size[0] and 0 < v < size[1]:
            place = (u, max(0, v - font.size - 2))
            draw.text(place, label, color, font, stroke_width=1, stroke_fill=(0, 0, 0))
    return image


def draw_bev(
    ego_from_world: np.ndarray,
    boxes: list[tuple[dict, tuple, int]],
    side: int,
    range_m: float,
    font,
) -> Image.Image:
    """Goal: (side, side) px top view centred on the ego, forward up, left on the left.

    Inputs: ego_from_world (4, 4), ego x forward and y left; boxes as in draw_camera. The line
    from a box's centre to its front shows the heading; the thin line from the centre is the
    distance a detection covers in 1 s at its predicted velocity."""
    image = Image.new("RGB", (side, side), BACKGROUND)
    draw = ImageDraw.Draw(image)
    scale = side / (2 * range_m)  # px per m

    def pixel(p):
        return side / 2 - p[1] * scale, side / 2 - p[0] * scale

    for radius in range(10, int(range_m) + 1, 10):
        draw.circle((side / 2, side / 2), radius * scale, outline=GRID_LINE)
        draw.text((side / 2 + 3, side / 2 - radius * scale), f"{radius} m", GRID_LINE, font)
    for record, color, line_width in boxes:
        corners = transform(ego_from_world, box_corners(record))
        front, back = corners[:2].mean(0), corners[4:6].mean(0)
        center = (front + back) / 2
        outline = [pixel(corners[i]) for i in (0, 1, 5, 4, 0)]  # the top face
        draw.line(outline, fill=color, width=line_width)
        draw.line([pixel(center), pixel(front)], fill=color, width=line_width)
        if "velocity" in record:
            step = ego_from_world[:3, :3] @ [*record["velocity"], 0.0]
            draw.line([pixel(center), pixel(center + step)], fill=color, width=1)
    x, y = side / 2, side / 2
    draw.polygon([(x, y - 9), (x - 6, y + 7), (x + 6, y + 7)], fill=TEXT)  # the ego car
    return image


def render_frame(
    frame: MultiCameraFrame,
    cameras: tuple[str, ...],
    detections: list[dict],
    ground_truth: list[dict],
    config: VideoConfig,
    caption: str,
) -> Image.Image:
    """Goal: the whole video frame, RGB: 3 x 2 camera views, the top view on the right.

    Inputs: frame; cameras, the channel names in the frame's camera order; detections and
    ground_truth, records in the world frame (ground_truth may be empty); caption, the text at
    the top left of the top view. Detections under config.score_threshold are left out."""
    with Image.open(frame.image_paths[0]) as first:
        width = config.camera_width // 2 * 2  # H.264 needs even sizes
        height = round(width * first.height / first.width / 2) * 2
    font = ImageFont.load_default(max(11, width // 45))
    boxes = [(r, GROUND_TRUTH, 2) for r in ground_truth]
    boxes += [
        (r, COLOR[r["detection_name"]], 2)
        for r in sorted(detections, key=lambda r: r["detection_score"])  # best ones on top
        if r["detection_score"] >= config.score_threshold
    ]

    side = 2 * height
    canvas = Image.new("RGB", (3 * width + side, side), BACKGROUND)
    reference_from_world = np.linalg.inv(frame.reference_to_world)
    for row, names in enumerate(GRID):
        for column, name in enumerate(names):
            i = cameras.index(name)
            camera_from_world = np.linalg.inv(frame.camera_to_reference[i]) @ reference_from_world
            view = draw_camera(
                path=frame.image_paths[i],
                k=frame.intrinsics[i],
                camera_from_world=camera_from_world,
                boxes=boxes,
                size=(width, height),
                font=font,
            )
            ImageDraw.Draw(view).text(
                (6, 4), name, TEXT, font, stroke_width=2, stroke_fill=(0, 0, 0)
            )
            canvas.paste(view, (column * width, row * height))

    bev = draw_bev(np.linalg.inv(frame.ego_to_world), boxes, side, config.bev_range_m, font)
    draw = ImageDraw.Draw(bev)
    draw.text((8, 6), caption, TEXT, font)
    legend = [(name, color) for name, (color, _) in GROUPS.items()]
    if ground_truth:
        legend.append(("labelled (ground truth)", GROUND_TRUTH))
    for line, (name, color) in enumerate(reversed(legend), start=1):
        draw.text((8, side - 6 - line * (font.size + 4)), name, color, font)
    canvas.paste(bev, (3 * width, 0))
    return canvas
