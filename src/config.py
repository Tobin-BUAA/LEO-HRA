"""Paper-aligned configuration for the Starlink TLE experiments."""

# Public orbital input used by every experiment.
TLE_LOCAL_PATH = "dataset/starlink.tle"

# Experiment switches.
RUN_HBC_CALCULATION = True
RUN_ATTACK_SIMULATION = True

# Dynamic topology and access-layer configuration (Table 1).
ACTIVE_BEAMS = 12
USER_TOPK = 3
USER_CANDIDATE_K = 30
USER_TOTAL = 800
GW_VISIBLE_K = 20
ACTIVE_SAT_MODE = "expand"
ACTIVE_SAT_NEIGHBORS = 4
ACTIVE_SAT_HOPS = 2
ISL_NEIGHBORS = 4
SAT_MAX_GW_LINKS = 2
MIN_ELEVATION = 25.0

# Five snapshots over the 90-minute evaluation window.
TIME_TICKS = list(range(0, 91))
HBC_CALCULATION_TIME_SAMPLES = 5

# HBC weights from Eq. (29).
HBC_BETA1 = 0.50
HBC_BETA2 = 0.30
HBC_BETA3 = 0.20

# RQ2 and RQ3 are deliberately configured as separate failure models.
# CIR is evaluated only for 40%-90% capacity degradation.
CIR_CAPACITY_DEGRADATION_RATIOS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# UIR is evaluated only for complete target removal.
UIR_HARD_OUTAGE_RATIO = 1.0
ATTACK_SIMULATION_FRACTION_STEP = 0.01
ATTACK_SIMULATION_FRACTION_MAX = 0.15
ATTACK_SIMULATION_RUNS = 3

# Output controls.
OUTPUT_DIR = "results/LEO-HRA-Main"
SNAPSHOT_STATS = True
