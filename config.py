"""Every setting of the study in one place. PLAN.md explains them."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
NETWORK = ROOT / "external" / "stsbench" / "encoding"      # holds baselines/dorsalnet

# Clips
SIZE, FRAMES = 112, 8              # pixels, frames
DOTS, SPEED, RADIUS = 40, 2.0, 18  # dots per clip, pixels per frame, circle radius in pixels
SETTLE = 400                       # frames the dots move before the first recorded frame
PIXELS_PER_DEGREE = 3.6            # 18 pixels stand for 5 degrees (Awada 2022)
TASKS = ("lr", "ud", "flow", "rot")
PLACES = {"healthy": (30, 24), "healthy_far": (30, 88),    # (x, y) centre in pixels
          "trained": (82, 24), "d4": (82, 28), "d8": (82, 32), "d16": (82, 40), "d32": (82, 56), "far": (82, 88)}

# Damage and noise
GRID = 28                          # the s1 map is 28 x 28 cells of 4 pixels
SPARED = 0.15                      # share of places still alive in the right half
NOISE = 2.0                        # times the standard deviation of s1 on clean healthy clips
NOISE_CLIPS = 50

# Training
TRAIN_CLIPS, TRAIN_COHERENCE, PASSES, BATCH = 300, 0.60, 8, 30
RATE_GAIN, RATE_READOUT = 0.03, 0.01

# Test
FIT_CLIPS, FIT_COHERENCE, TEST_CLIPS = 200, 0.60, 400
COHERENCES = (0.15, 0.30, 0.60, 1.00)

# Patients and copies
DEBUG_PATIENTS = range(100, 105)
PILOT_PATIENTS = range(1100, 1116)
FINAL_PATIENTS = range(200, 230)
COPIES = ("none", "sham_dots", "sham_flow", "dots", "flow", "dots_shared", "flow_shared")
UNPRACTISED = ("ud", "rot")
PRACTISED = {"dots": "lr", "flow": "flow"}

# Stages
DAMAGE_LEVELS = (0.0, 0.05, 0.15, 0.30, 0.50)
SPREAD_PLACES = {"trained": 0, "d4": 4, "d8": 8, "d16": 16, "d32": 32}     # pixels below the trained place
CHECKS = {                         # each changes one thing in the main comparison
    "check_spared": {"spared": 0.30},
    "check_noise": {"noise_level": 3.0},
    "check_patchy": {"patchy": True},
    "check_passes": {"passes": 16},
    "check_coherence": {"dots_coherence": 0.30},
}
CHECK_NAMES = {"check_spared": "A: 30% spared", "check_noise": "B: noise at 3", "check_patchy": "C: survivors in islands",
               "check_passes": "D: 16 passes", "check_coherence": "E: dots practised at 30% coherence"}

# Statistics
FLIPS, RESAMPLES, ALPHA, STATS_SEED = 100_000, 10_000, 0.05, 0
EQUAL_SHARE = 0.10                 # "practically equal" limit, as a share of the room for recovery
CHECKS_NEEDED = 4

# Pilot rules, fixed before the pilots were run
HARDNESS_COHERENCES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00)
CEILING = 97.5                     # above this, percent correct cannot be used to match two tasks
TARGET_DIFFERENCE, TARGET_POWER, FEWEST_PATIENTS = 1.5, 0.80, 30

THREADS = 4
