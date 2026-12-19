"""The tennis court model (TLD-0014), ITF dimensions in metres: origin at the centre of the net, x to the right,
y towards the far baseline (the near player is at y < 0). Stdlib only: the app, the worker and the page share it."""

HALF_LENGTH = 11.885  # baseline to net
DOUBLES = 5.485  # half the doubles width (10.97 m)
SINGLES = 4.115  # half the singles width (8.23 m)
SERVICE = 6.40  # service line to net

POINTS = [  # (name, x, y), the 14 keypoints; their order is the order stored in court_shots
    ("far_left_doubles", -DOUBLES, HALF_LENGTH), ("far_right_doubles", DOUBLES, HALF_LENGTH),
    ("near_left_doubles", -DOUBLES, -HALF_LENGTH), ("near_right_doubles", DOUBLES, -HALF_LENGTH),
    ("far_left_singles", -SINGLES, HALF_LENGTH), ("far_right_singles", SINGLES, HALF_LENGTH),
    ("near_left_singles", -SINGLES, -HALF_LENGTH), ("near_right_singles", SINGLES, -HALF_LENGTH),
    ("far_service_left", -SINGLES, SERVICE), ("far_service_right", SINGLES, SERVICE),
    ("near_service_left", -SINGLES, -SERVICE), ("near_service_right", SINGLES, -SERVICE),
    ("far_t", 0.0, SERVICE), ("near_t", 0.0, -SERVICE),
]
LINES = [  # the painted lines, as pairs of keypoint indices
    (0, 1), (2, 3),  # baselines
    (0, 2), (1, 3),  # doubles sidelines
    (4, 6), (5, 7),  # singles sidelines
    (8, 9), (10, 11),  # service lines
    (12, 13),  # centre service line
]
METRES = [(x, y) for _, x, y in POINTS]
NET_END_X = DOUBLES  # the drawn net spans the doubles court: its real ends vary (posts 0.914 m outside it, or singles sticks)
NET_POST_H, NET_CENTRE_H = 1.07, 0.914  # tape height at the ends and at the centre strap
