"""
skeleton.py
===========
All topology data the rest of the program needs:

  · BODY_BONES         — 14 connections drawn for a clean body skeleton
  · FACE_KEY_INDICES   — 20 expressive FaceMesh-V2 indices used as model input
  · FACE_OUTLINE       — sparse face oval (indices) used in the 3-D viewer
  · FACEMESH_CONTOURS  — full contour edges (face oval, lips, eyes,
                          eyebrows) used to draw the face mesh on the
                          webcam image.  These constants used to live in
                          mp.solutions.face_mesh_connections, which has
                          been REMOVED from mediapipe ≥ 0.10.x — the
                          values are reproduced here verbatim from the
                          mediapipe source (Apache 2.0 licence).

  · BLENDSHAPE_NAMES   — the 52 blendshape category names returned by
                          FaceLandmarker-V2 in their canonical order.
"""

# ─────────────────────────────────────────────────────────────────────────────
# 33 canonical PoseLandmarker indices
# ─────────────────────────────────────────────────────────────────────────────
NOSE            = 0
LEFT_EYE_INNER  = 1
LEFT_EYE        = 2
LEFT_EYE_OUTER  = 3
RIGHT_EYE_INNER = 4
RIGHT_EYE       = 5
RIGHT_EYE_OUTER = 6
LEFT_EAR        = 7
RIGHT_EAR       = 8
MOUTH_LEFT      = 9
MOUTH_RIGHT     = 10
LEFT_SHOULDER   = 11
RIGHT_SHOULDER  = 12
LEFT_ELBOW      = 13
RIGHT_ELBOW     = 14
LEFT_WRIST      = 15
RIGHT_WRIST     = 16
LEFT_HIP        = 23
RIGHT_HIP       = 24
LEFT_KNEE       = 25
RIGHT_KNEE      = 26
LEFT_ANKLE      = 27
RIGHT_ANKLE     = 28
LEFT_FOOT_IDX   = 31
RIGHT_FOOT_IDX  = 32

# ─────────────────────────────────────────────────────────────────────────────
# Body bones for 3-D simulation (clean professional look)
# ─────────────────────────────────────────────────────────────────────────────
BODY_BONES = [
    # Torso
    (LEFT_SHOULDER,  RIGHT_SHOULDER),
    (LEFT_SHOULDER,  LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP,       RIGHT_HIP),
    # Arms
    (LEFT_SHOULDER,  LEFT_ELBOW),
    (LEFT_ELBOW,     LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW,    RIGHT_WRIST),
    # Legs
    (LEFT_HIP,       LEFT_KNEE),
    (LEFT_KNEE,      LEFT_ANKLE),
    (RIGHT_HIP,      RIGHT_KNEE),
    (RIGHT_KNEE,     RIGHT_ANKLE),
    # Feet
    (LEFT_ANKLE,     LEFT_FOOT_IDX),
    (RIGHT_ANKLE,    RIGHT_FOOT_IDX),
]

# Joints to draw as scatter points (no eye/ear/mouth pose dots — those
# come from the much richer face-mesh now).
BODY_KEYPOINTS = sorted({i for bone in BODY_BONES for i in bone} | {NOSE})


# ─────────────────────────────────────────────────────────────────────────────
# Face mesh: 20 curated FaceMesh-V2 indices used as LSTM features
# ─────────────────────────────────────────────────────────────────────────────
FACE_KEY_INDICES = [
    10,   # forehead centre
    152,  # chin tip
    234,  # left cheek
    454,  # right cheek
    1,    # nose tip
    6,    # nose bridge
    33,   # left eye outer corner
    133,  # left eye inner corner
    362,  # right eye inner corner
    263,  # right eye outer corner
    61,   # left mouth corner
    291,  # right mouth corner
    13,   # upper-lip top
    14,   # lower-lip bottom
    105,  # left eyebrow outer
    334,  # right eyebrow outer
    55,   # left eyebrow inner
    285,  # right eyebrow inner
    132,  # left jaw
    361,  # right jaw
]
assert len(FACE_KEY_INDICES) == 20

# Sparse face outline drawn as a soft loop in 3-D
FACE_OUTLINE = [10, 338, 297, 332, 284, 389, 454,
                361, 397, 152, 172, 132,
                234, 162, 54, 103, 67, 109, 10]


# ─────────────────────────────────────────────────────────────────────────────
# FaceMesh contour edges — reproduced from mediapipe's face_mesh_connections.py
# (Google, Apache 2.0).  These constants are no longer shipped with the
# Tasks-API mediapipe pip wheel, so we keep our own copy.
# ─────────────────────────────────────────────────────────────────────────────
FACEMESH_LIPS = frozenset([
    (61, 146), (146, 91), (91, 181), (181, 84), (84, 17),
    (17, 314), (314, 405), (405, 321), (321, 375), (375, 291),
    (61, 185), (185, 40), (40, 39), (39, 37), (37, 0), (0, 267),
    (267, 269), (269, 270), (270, 409), (409, 291),
    (78, 95), (95, 88), (88, 178), (178, 87), (87, 14),
    (14, 317), (317, 402), (402, 318), (318, 324), (324, 308),
    (78, 191), (191, 80), (80, 81), (81, 82), (82, 13),
    (13, 312), (312, 311), (311, 310), (310, 415), (415, 308),
])

FACEMESH_LEFT_EYE = frozenset([
    (263, 249), (249, 390), (390, 373), (373, 374),
    (374, 380), (380, 381), (381, 382), (382, 362),
    (263, 466), (466, 388), (388, 387), (387, 386),
    (386, 385), (385, 384), (384, 398), (398, 362),
])

FACEMESH_LEFT_EYEBROW = frozenset([
    (276, 283), (283, 282), (282, 295), (295, 285),
    (300, 293), (293, 334), (334, 296), (296, 336),
])

FACEMESH_RIGHT_EYE = frozenset([
    (33, 7), (7, 163), (163, 144), (144, 145),
    (145, 153), (153, 154), (154, 155), (155, 133),
    (33, 246), (246, 161), (161, 160), (160, 159),
    (159, 158), (158, 157), (157, 173), (173, 133),
])

FACEMESH_RIGHT_EYEBROW = frozenset([
    (46, 53), (53, 52), (52, 65), (65, 55),
    (70, 63), (63, 105), (105, 66), (66, 107),
])

FACEMESH_FACE_OVAL = frozenset([
    (10, 338), (338, 297), (297, 332), (332, 284),
    (284, 251), (251, 389), (389, 356), (356, 454),
    (454, 323), (323, 361), (361, 288), (288, 397),
    (397, 365), (365, 379), (379, 378), (378, 400),
    (400, 377), (377, 152), (152, 148), (148, 176),
    (176, 149), (149, 150), (150, 136), (136, 172),
    (172, 58), (58, 132), (132, 93), (93, 234),
    (234, 127), (127, 162), (162, 21), (21, 54),
    (54, 103), (103, 67), (67, 109), (109, 10),
])

FACEMESH_CONTOURS = frozenset().union(
    FACEMESH_LIPS, FACEMESH_LEFT_EYE, FACEMESH_LEFT_EYEBROW,
    FACEMESH_RIGHT_EYE, FACEMESH_RIGHT_EYEBROW, FACEMESH_FACE_OVAL,
)


# ─────────────────────────────────────────────────────────────────────────────
# Blendshape categories returned by FaceLandmarker-V2 (52 entries, in order)
# Source: mediapipe Tasks API face_landmarker (canonical category list).
# ─────────────────────────────────────────────────────────────────────────────
BLENDSHAPE_NAMES = [
    "_neutral",
    "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft",   "eyeLookInRight",
    "eyeLookOutLeft",  "eyeLookOutRight",
    "eyeLookUpLeft",   "eyeLookUpRight",
    "eyeSquintLeft",   "eyeSquintRight",
    "eyeWideLeft",     "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
]
assert len(BLENDSHAPE_NAMES) == 52
